//! Fast binary GGUF v2/v3 parser for `vram-orchestrator`.
//!
//! Reads only the header, selected metadata keys (skipping large arrays such as
//! `tokenizer.ggml.tokens` via `BufReader::seek_relative`), and the `tensor_info` table.
//! Supports multi-file split GGUF sets (`-NNNNN-of-MMMMM.gguf`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_ARRAY_DEPTH: u32 = 8;
/// Hard upper bound on transformer layers to prevent OOM DoS from untrusted GGUF headers.
pub const MAX_BLOCK_COUNT: u32 = 2048;
/// Hard upper bound on split GGUF shard counts (`*-00001-of-MMMMM.gguf`).
pub const MAX_SHARDS: u32 = 512;
/// Hard upper bound on GGUF metadata KV entries.
pub const MAX_KV_COUNT: u64 = 1_000_000;
/// Hard upper bound on GGUF tensor table entries.
pub const MAX_TENSOR_COUNT: u64 = 200_000;
/// Hard upper bound on any single allocated GGUF metadata string (16 MiB).
pub const MAX_METADATA_STRING_LEN: u64 = 16 * 1024 * 1024;
/// Threshold below which cross-buffer skips consume via `fill_buf()` instead of discarding the buffer.
const SMALL_SKIP_THRESHOLD: u64 = 4096;

/// Error returned when a GGUF header or tensor table ends prematurely
/// (e.g. a partial HTTP `Range` buffer that needs a larger fetch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderTruncated;

impl std::fmt::Display for HeaderTruncated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GGUF header truncated (more bytes required)")
    }
}

impl std::error::Error for HeaderTruncated {}

/// Returns `true` when `err` (anywhere in its source chain) represents [`HeaderTruncated`].
pub fn is_header_truncated(err: &anyhow::Error) -> bool {
    err.downcast_ref::<HeaderTruncated>().is_some()
        || err
            .chain()
            .any(|c| c.downcast_ref::<HeaderTruncated>().is_some())
}

/// Alias matching discovery terminology without duplicating [`GgufModelInfo`].
pub type GgufMetadata = GgufModelInfo;

/// Checks whether a filename refers to a multimodal projector (`mmproj`) file.
pub fn is_mmproj_filename(file_name: &str) -> bool {
    file_name.to_ascii_lowercase().contains("mmproj")
}

/// Checks whether a filename refers to an `imatrix` calibration file.
pub fn is_imatrix_filename(file_name: &str) -> bool {
    file_name.to_ascii_lowercase().contains("imatrix")
}

/// Returns `(block_elements, block_bytes)` for known `ggml_type` IDs.
pub const fn ggml_type_block_spec(ty: u32) -> Option<(u64, u64)> {
    match ty {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        _ => None,
    }
}

pub const fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        _ => "UNKNOWN",
    }
}

/// Computes exact tensor byte size in ggml storage layout (row-major `ne0`).
pub fn tensor_byte_size(dims: &[u64], ggml_type: u32) -> Result<u64> {
    if dims.is_empty() {
        return Ok(0);
    }
    let (block_elems, block_bytes) = ggml_type_block_spec(ggml_type)
        .ok_or_else(|| anyhow!("unsupported ggml_type id: {ggml_type}"))?;
    let ne0 = dims[0];
    if ne0 == 0 {
        return Ok(0);
    }
    let rows = dims[1..]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("tensor dimension overflow: {dims:?}"))?;
    let row_bytes = ne0
        .div_ceil(block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| anyhow!("tensor row size overflow: ne0={ne0}, type={ggml_type}"))?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("tensor total size overflow: dims={dims:?}, type={ggml_type}"))
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerFootprint {
    pub index: u32,
    pub dense_bytes: u64,
    pub moe_expert_bytes: u64,
    pub head_count_kv: u32,
    pub is_recurrent: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SsmInfo {
    pub conv_kernel: u32,
    pub state_size: u32,
    pub inner_size: u32,
    pub group_count: u32,
    pub time_step_rank: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufModelInfo {
    pub path: PathBuf,
    pub shards: Vec<PathBuf>,
    pub version: u32,
    pub architecture: String,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub block_count: u32,
    pub context_length: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub head_count_kv_per_layer: Vec<u32>,
    pub key_length: u32,
    pub value_length: u32,
    pub sliding_window: Option<u32>,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub nextn_predict_layers: u32,
    pub has_mtp: bool,
    /// Block indices belonging to built-in MTP / nextn speculative prediction layers.
    pub mtp_layer_indices: Vec<u32>,
    /// Total byte size of all MTP / nextn tensors (attention, projections, norms, experts).
    pub mtp_bytes: u64,
    pub tokenizer_model: Option<String>,
    pub vocab_size: Option<u64>,
    pub ssm: Option<SsmInfo>,
    pub tensor_count: u64,
    pub total_weights_bytes: u64,
    pub token_embd_bytes: u64,
    pub per_layer_embd_bytes: u64,
    pub output_bytes: u64,
    pub dense_layer_bytes: u64,
    pub moe_expert_bytes: u64,
    /// Exact routed MoE expert tensor bytes per block index `N` (`blk.<N>.ffn_.*_exps.weight`).
    pub moe_layer_bytes: BTreeMap<u32, u64>,
    pub other_bytes: u64,
    pub layers: Vec<LayerFootprint>,
    pub file_size_bytes: u64,
    pub parse_time_us: u64,
}

impl GgufModelInfo {
    pub fn parse(path: &Path) -> Result<Self> {
        let start = Instant::now();
        let entry = resolve_model_entry(path)?;
        let shards = discover_shards(&entry)?;
        // Always canonicalize to shard 1 when a secondary shard (`*-00002-of-*`) was passed.
        let canonical_entry = shards.first().cloned().unwrap_or(entry);

        // Parse header + metadata + tensor_info of shard 0 (or entry if single-file).
        let mut meta = RawMetadata::default();
        let mut version = 0u32;
        let mut tensor_count = 0u64;
        let mut file_size_bytes = 0u64;
        let mut tensors: Vec<RawTensor> = Vec::new();

        for (idx, shard_path) in shards.iter().enumerate() {
            let file = File::open(shard_path)
                .with_context(|| format!("failed to open GGUF file: {}", shard_path.display()))?;
            let meta_fs = file.metadata()?;
            let shard_len = meta_fs.len();
            file_size_bytes = file_size_bytes.saturating_add(shard_len);

            let mut reader = GgufReader::new(file, 0, Some(shard_len), false);
            let header = read_header(&mut reader)
                .with_context(|| format!("invalid GGUF header in {}", shard_path.display()))?;
            if idx == 0 {
                version = header.version;
            }
            tensor_count = tensor_count.saturating_add(header.tensor_count);
            if tensor_count > MAX_TENSOR_COUNT {
                bail!(
                    "GGUF cumulative tensor_count {tensor_count} exceeds safety limit ({MAX_TENSOR_COUNT})"
                );
            }

            if idx == 0 {
                meta = read_metadata(&mut reader, header.metadata_kv_count).with_context(|| {
                    format!("failed reading metadata in {}", shard_path.display())
                })?;
            } else {
                skip_metadata(&mut reader, header.metadata_kv_count).with_context(|| {
                    format!("failed skipping metadata in {}", shard_path.display())
                })?;
            }

            read_tensors(&mut reader, header.tensor_count, &mut tensors).with_context(|| {
                format!("failed reading tensor_info in {}", shard_path.display())
            })?;
        }

        assemble_model_info(
            canonical_entry,
            shards,
            version,
            meta,
            tensor_count,
            tensors,
            file_size_bytes,
            start.elapsed().as_micros() as u64,
        )
    }

    pub fn is_moe(&self) -> bool {
        self.expert_count > 0 || self.moe_expert_bytes > 0
    }

    pub fn kv_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| !l.is_recurrent && l.head_count_kv > 0)
            .count()
    }

    pub fn recurrent_layer_count(&self) -> usize {
        self.layers.iter().filter(|l| l.is_recurrent).count()
    }

    pub fn head_count_kv_summary(&self) -> u32 {
        self.head_count_kv_per_layer
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
    }

    /// Returns `(k_elements_per_token, v_elements_per_token)` across all non-recurrent KV layers.
    pub fn kv_elements_per_token(&self) -> (u64, u64) {
        let mut k = 0u64;
        let mut v = 0u64;
        for layer in &self.layers {
            if !layer.is_recurrent && layer.head_count_kv > 0 {
                k = k.saturating_add(layer.head_count_kv as u64 * self.key_length as u64);
                v = v.saturating_add(layer.head_count_kv as u64 * self.value_length as u64);
            }
        }
        (k, v)
    }

    pub fn has_large_per_layer_embd(&self) -> bool {
        self.per_layer_embd_bytes > 512 * 1024 * 1024
    }

    /// Routed MoE expert bytes not covered by `blk.<N>.ffn_.*_exps.weight` layer entries.
    /// Invariant: `self.moe_layer_bytes.values().sum::<u64>() + self.unindexed_moe_bytes() == self.moe_expert_bytes`.
    pub fn unindexed_moe_bytes(&self) -> u64 {
        let indexed: u64 = self
            .moe_layer_bytes
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        self.moe_expert_bytes.saturating_sub(indexed)
    }
}

/// Parses a GGUF v2/v3 header, metadata, and `tensor_info` table from any seekable reader
/// (e.g. a local file or an HTTP `Range` buffer wrapped in `std::io::Cursor<Vec<u8>>`).
///
/// Returns [`HeaderTruncated`] (detectable via [`is_header_truncated`]) if the reader ends
/// before the header, metadata, or tensor table completes.
pub fn parse_gguf_header_from_reader<R: Read + Seek>(
    reader: &mut R,
    total_file_bytes: u64,
    shard_count: usize,
    _mmproj_bytes: u64,
) -> Result<GgufMetadata> {
    let start = Instant::now();
    if shard_count > MAX_SHARDS as usize {
        bail!("GGUF shard_count {shard_count} exceeds safety limit ({MAX_SHARDS})");
    }
    let start_pos = reader
        .stream_position()
        .context("failed to read initial GGUF stream position")?;
    let end_pos = reader
        .seek(SeekFrom::End(0))
        .context("failed to determine GGUF reader length")?;
    reader
        .seek(SeekFrom::Start(start_pos))
        .context("failed to rewind GGUF reader")?;

    let mut gguf_reader = GgufReader::new(reader, start_pos, Some(end_pos), true);
    let header = read_header(&mut gguf_reader)?;
    let meta = read_metadata(&mut gguf_reader, header.metadata_kv_count)?;
    let mut tensors = Vec::new();
    read_tensors(&mut gguf_reader, header.tensor_count, &mut tensors)?;

    let shards = (0..shard_count.max(1))
        .map(|i| PathBuf::from(format!("remote-shard-{i}")))
        .collect();
    assemble_model_info(
        PathBuf::from("remote.gguf"),
        shards,
        header.version,
        meta,
        header.tensor_count,
        tensors,
        total_file_bytes,
        start.elapsed().as_micros() as u64,
    )
}

/// Compatibility wrapper for parsing a local GGUF file (or split-GGUF directory).
pub fn parse_gguf_file(path: &Path) -> Result<GgufMetadata> {
    GgufModelInfo::parse(path)
}

#[allow(clippy::too_many_arguments)]
fn assemble_model_info(
    entry: PathBuf,
    shards: Vec<PathBuf>,
    version: u32,
    meta: RawMetadata,
    tensor_count: u64,
    tensors: Vec<RawTensor>,
    file_size_bytes: u64,
    parse_time_us: u64,
) -> Result<GgufModelInfo> {
    let arch = meta.architecture.unwrap_or_else(|| "unknown".to_string());
    let block_count = meta.block_count.unwrap_or(0);
    if block_count > MAX_BLOCK_COUNT {
        bail!("GGUF block_count {block_count} exceeds safety limit ({MAX_BLOCK_COUNT})");
    }
    let embedding_length = meta.embedding_length.unwrap_or(0);
    let head_count = meta.head_count.unwrap_or(0);
    let key_length = meta
        .key_length
        .unwrap_or_else(|| embedding_length.checked_div(head_count).unwrap_or(0));
    let value_length = meta.value_length.unwrap_or(key_length);

    let mut layers: Vec<LayerFootprint> = (0..block_count)
        .map(|i| {
            let kv = meta
                .head_count_kv_per_layer
                .get(i as usize)
                .copied()
                .or(meta.head_count_kv_scalar)
                .unwrap_or(head_count);
            let is_recurrent = meta
                .recurrent_layers
                .get(i as usize)
                .copied()
                .unwrap_or(false);
            LayerFootprint {
                index: i,
                dense_bytes: 0,
                moe_expert_bytes: 0,
                head_count_kv: kv,
                is_recurrent,
            }
        })
        .collect();

    let nextn_predict_layers = meta.nextn_predict_layers.unwrap_or(0);
    let mut explicit_mtp_indices: BTreeSet<u32> = BTreeSet::new();
    let mut has_external_nextn_blocks = false;
    let ext_end = block_count.saturating_add(nextn_predict_layers);
    for t in &tensors {
        if let Some(layer_idx) = parse_block_index(&t.name) {
            if let Ok(idx_u32) = u32::try_from(layer_idx) {
                if is_mtp_tensor_name(&t.name) {
                    explicit_mtp_indices.insert(idx_u32);
                }
                if nextn_predict_layers > 0 && idx_u32 >= block_count && idx_u32 < ext_end {
                    has_external_nextn_blocks = true;
                }
            }
        }
    }
    let mut mtp_idx_set: BTreeSet<u32> = explicit_mtp_indices.clone();
    if nextn_predict_layers > 0 {
        if has_external_nextn_blocks {
            // Architectures like Qwen4 / DeepSeek-V3 store MTP blocks at `blk.<block_count>..`
            // (e.g. `blk.40.*` for a 40-layer model): do NOT misclassify `blk.39` as MTP.
            for i in block_count..ext_end {
                mtp_idx_set.insert(i);
            }
        } else if explicit_mtp_indices.is_empty() && block_count > nextn_predict_layers {
            // Fallback for architectures where `nextn` blocks sit inside `0..block_count`.
            let start_idx = block_count - nextn_predict_layers;
            for i in start_idx..block_count {
                mtp_idx_set.insert(i);
            }
        }
    }

    let mut total_weights_bytes = 0u64;
    let mut token_embd_bytes = 0u64;
    let mut per_layer_embd_bytes = 0u64;
    let mut output_bytes = 0u64;
    let mut dense_layer_bytes = 0u64;
    let mut moe_expert_bytes = 0u64;
    let mut moe_layer_bytes: BTreeMap<u32, u64> = BTreeMap::new();
    let mut mtp_bytes = 0u64;
    let mut other_bytes = 0u64;

    for t in tensors {
        let bytes = tensor_byte_size(&t.dims, t.ggml_type).with_context(|| {
            format!(
                "failed computing size for tensor '{}' (dims={:?}, type={})",
                t.name, t.dims, t.ggml_type
            )
        })?;
        total_weights_bytes = total_weights_bytes.saturating_add(bytes);

        if let Some(layer_idx) = parse_block_index(&t.name) {
            // Classify MTP/nextn blocks BEFORE extending `layers` so external `blk.<block_count>`
            // tensors never inflate `total_layers` / `block_count` or KV cache counts.
            if u32::try_from(layer_idx)
                .ok()
                .is_some_and(|idx_u32| mtp_idx_set.contains(&idx_u32))
            {
                mtp_bytes = mtp_bytes.saturating_add(bytes);
                continue;
            }
            if layer_idx >= layers.len() && layer_idx < MAX_BLOCK_COUNT as usize {
                while layers.len() <= layer_idx {
                    let i = layers.len() as u32;
                    layers.push(LayerFootprint {
                        index: i,
                        dense_bytes: 0,
                        moe_expert_bytes: 0,
                        head_count_kv: meta.head_count_kv_scalar.unwrap_or(head_count),
                        is_recurrent: false,
                    });
                }
            }
            if is_routed_moe_expert(&t.name) {
                moe_expert_bytes = moe_expert_bytes.saturating_add(bytes);
                if is_overrideable_moe_expert_weight(&t.name) {
                    if let Ok(idx_u32) = u32::try_from(layer_idx) {
                        let entry = moe_layer_bytes.entry(idx_u32).or_insert(0);
                        *entry = entry.saturating_add(bytes);
                    }
                }
                if let Some(layer) = layers.get_mut(layer_idx) {
                    layer.moe_expert_bytes = layer.moe_expert_bytes.saturating_add(bytes);
                }
            } else {
                dense_layer_bytes = dense_layer_bytes.saturating_add(bytes);
                if let Some(layer) = layers.get_mut(layer_idx) {
                    layer.dense_bytes = layer.dense_bytes.saturating_add(bytes);
                }
            }
        } else if is_mtp_tensor_name(&t.name) {
            mtp_bytes = mtp_bytes.saturating_add(bytes);
        } else if t.name.starts_with("per_layer_token_embd") || t.name.contains(".ple.") {
            per_layer_embd_bytes = per_layer_embd_bytes.saturating_add(bytes);
        } else if t.name.starts_with("token_embd") {
            token_embd_bytes = token_embd_bytes.saturating_add(bytes);
        } else if t.name.starts_with("output") {
            output_bytes = output_bytes.saturating_add(bytes);
        } else {
            other_bytes = other_bytes.saturating_add(bytes);
        }
    }

    // Exclude MTP / nextn speculative prediction layers from working transformer `layers`
    // so `block_count` / `total_layers` and KV cache layer counts reflect only working layers
    // (e.g., Qwen4-35B-A3B has `block_count=41, nextn_predict_layers=1` -> 40 working layers + 1 MTP layer).
    if !mtp_idx_set.is_empty() {
        layers.retain(|l| !mtp_idx_set.contains(&l.index));
    }

    let mtp_layer_indices: Vec<u32> = mtp_idx_set.into_iter().collect();
    let has_mtp = !mtp_layer_indices.is_empty() || mtp_bytes > 0 || nextn_predict_layers > 0;
    let head_count_kv_per_layer = layers.iter().map(|l| l.head_count_kv).collect();
    let ssm = match (
        meta.ssm_conv_kernel,
        meta.ssm_state_size,
        meta.ssm_inner_size,
    ) {
        (Some(conv_kernel), Some(state_size), Some(inner_size)) => Some(SsmInfo {
            conv_kernel,
            state_size,
            inner_size,
            group_count: meta.ssm_group_count.unwrap_or(0),
            time_step_rank: meta.ssm_time_step_rank.unwrap_or(0),
        }),
        _ => None,
    };

    Ok(GgufModelInfo {
        path: entry,
        shards,
        version,
        architecture: arch,
        name: meta.name,
        file_type: meta.file_type,
        block_count: layers.len() as u32,
        context_length: meta.context_length.unwrap_or(0),
        embedding_length,
        head_count,
        head_count_kv_per_layer,
        key_length,
        value_length,
        sliding_window: meta.sliding_window,
        expert_count: meta.expert_count.unwrap_or(0),
        expert_used_count: meta.expert_used_count.unwrap_or(0),
        nextn_predict_layers,
        has_mtp,
        mtp_layer_indices,
        mtp_bytes,
        tokenizer_model: meta.tokenizer_model,
        vocab_size: meta.vocab_size,
        ssm,
        tensor_count,
        total_weights_bytes,
        token_embd_bytes,
        per_layer_embd_bytes,
        output_bytes,
        dense_layer_bytes,
        moe_expert_bytes,
        moe_layer_bytes,
        other_bytes,
        layers,
        file_size_bytes,
        parse_time_us,
    })
}

/// Estimates the weight byte footprint of a multimodal projector (`--mmproj`) file.
/// Parses the GGUF header and sums exact tensor sizes; falls back to file size if the
/// format is non-standard or contains an unknown `ggml_type`.
pub fn estimate_mmproj_bytes(path: &Path) -> Result<u64> {
    let file_size = fs::metadata(path)
        .with_context(|| format!("failed to stat mmproj file: {}", path.display()))?
        .len();
    match parse_gguf_tensor_total_bytes(path) {
        Ok(total) if total > 0 => Ok(total),
        _ => Ok(file_size),
    }
}

fn parse_gguf_tensor_total_bytes(path: &Path) -> Result<u64> {
    let file = File::open(path)
        .with_context(|| format!("failed to open mmproj GGUF file: {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut reader = GgufReader::new(file, 0, Some(file_len), false);
    let header = read_header(&mut reader)
        .with_context(|| format!("invalid GGUF header in {}", path.display()))?;
    skip_metadata(&mut reader, header.metadata_kv_count)
        .with_context(|| format!("failed skipping metadata in {}", path.display()))?;
    let mut tensors = Vec::new();
    read_tensors(&mut reader, header.tensor_count, &mut tensors)
        .with_context(|| format!("failed reading tensor_info in {}", path.display()))?;
    let mut total = 0u64;
    for t in tensors {
        let bytes = tensor_byte_size(&t.dims, t.ggml_type)?;
        total = total.saturating_add(bytes);
    }
    Ok(total)
}

/// Resolves a model file path from either a `.gguf` file or a directory containing `.gguf` files.
pub fn resolve_model_entry(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        bail!("model path does not exist: {}", path.display());
    }
    let mut ggufs: Vec<PathBuf> = fs::read_dir(path)
        .with_context(|| format!("failed reading directory: {}", path.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    if ggufs.is_empty() {
        bail!("no .gguf files found in directory: {}", path.display());
    }
    ggufs.sort();

    // Prefer real model files over mmproj / imatrix helpers when others exist.
    let primary: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !name.contains("mmproj") && !name.contains("imatrix")
        })
        .cloned()
        .collect();
    let pool = if primary.is_empty() { &ggufs } else { &primary };

    if let Some(first_shard) = pool.iter().find(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| parse_split_filename(n).is_some_and(|(_, idx, _)| idx == 1))
    }) {
        return Ok(first_shard.clone());
    }
    Ok(pool[0].clone())
}

/// Discovers all shards belonging to the same split GGUF set (sorted by shard index).
pub fn discover_shards(entry: &Path) -> Result<Vec<PathBuf>> {
    let Some(file_name) = entry.file_name().and_then(|s| s.to_str()) else {
        return Ok(vec![entry.to_path_buf()]);
    };
    let Some((prefix, _idx, total)) = parse_split_filename_unchecked(file_name) else {
        return Ok(vec![entry.to_path_buf()]);
    };
    if total > MAX_SHARDS {
        bail!("split GGUF shard count {total} exceeds safety limit ({MAX_SHARDS})");
    }
    let Some(parent) = entry.parent() else {
        return Ok(vec![entry.to_path_buf()]);
    };
    let width = shard_digit_width(file_name);
    let mut by_idx: BTreeMap<u32, PathBuf> = BTreeMap::new();
    let mut missing = Vec::new();
    for i in 1..=total {
        let candidate = parent.join(format!("{prefix}-{i:0width$}-of-{total:0width$}.gguf"));
        if candidate.is_file() {
            by_idx.insert(i, candidate);
        } else {
            missing.push(i);
        }
    }

    // Fallback for case-sensitive filesystems (e.g. Linux/ext4) when shards differ in case
    // such as `-00001-OF-00002.GGUF` alongside `-00002-of-00002.gguf`.
    if !missing.is_empty() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(rd) = std::fs::read_dir(dir) {
            for item in rd.flatten() {
                let p = item.path();
                if !p.is_file() {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let Some((cand_prefix, cand_idx, cand_total)) = parse_split_filename(name) {
                    if cand_total == total && cand_prefix.eq_ignore_ascii_case(prefix) {
                        by_idx.entry(cand_idx).or_insert(p);
                    }
                }
            }
        }
        missing = (1..=total).filter(|i| !by_idx.contains_key(i)).collect();
    }

    if by_idx.is_empty() {
        return Ok(vec![entry.to_path_buf()]);
    }
    if !missing.is_empty() {
        bail!(
            "split GGUF set '{}' is incomplete: found {}/{} shards (missing shard indices: {:?})",
            prefix,
            by_idx.len(),
            total,
            missing
        );
    }
    Ok(by_idx.into_values().collect())
}

/// Safely strips an ASCII case-insensitive `.gguf` suffix without risking UTF-8 boundary panics.
fn strip_gguf_suffix(file_name: &str) -> Option<&str> {
    let bytes = file_name.as_bytes();
    if bytes.len() >= 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        Some(&file_name[..file_name.len() - 5])
    } else {
        None
    }
}

pub fn shard_digit_width(file_name: &str) -> usize {
    let stem = strip_gguf_suffix(file_name).unwrap_or(file_name);
    stem.to_ascii_lowercase()
        .rfind("-of-")
        .map(|pos| stem[pos + 4..].len())
        .unwrap_or(5)
}

/// Returns `true` when `file_name` is a secondary split shard (`index > 1`, e.g. `*-00002-of-00002.gguf`).
pub fn is_secondary_split_shard(file_name: &str) -> bool {
    parse_split_filename(file_name).is_some_and(|(_, idx, _)| idx > 1)
}

/// Parses `<prefix>-00001-of-00002.gguf` (case-insensitive) without capping `total` to `MAX_SHARDS`,
/// allowing callers like `discover_shards` / `scan_local_dirs` to explicitly reject excessive shard counts.
pub fn parse_split_filename_unchecked(file_name: &str) -> Option<(&str, u32, u32)> {
    let stem = strip_gguf_suffix(file_name)?;
    let lower_stem = stem.to_ascii_lowercase();
    let of_pos = lower_stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let before_of = &stem[..of_pos];
    let idx_dash = before_of.rfind('-')?;
    let idx_str = &before_of[idx_dash + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let prefix = &before_of[..idx_dash];
    if prefix.is_empty() {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if total == 0 || idx == 0 || idx > total {
        return None;
    }
    Some((prefix, idx, total))
}

/// Parses `<prefix>-00001-of-00002.gguf` (case-insensitive) into `(prefix, 1-based index, total)`.
/// Rejects shard totals exceeding [`MAX_SHARDS`] to prevent DoS / OOM.
pub fn parse_split_filename(file_name: &str) -> Option<(&str, u32, u32)> {
    let (prefix, idx, total) = parse_split_filename_unchecked(file_name)?;
    if total > MAX_SHARDS {
        return None;
    }
    Some((prefix, idx, total))
}

fn parse_block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

fn is_mtp_tensor_name(name: &str) -> bool {
    name.contains(".nextn.")
        || name.contains(".mtp.")
        || name.starts_with("nextn.")
        || name.starts_with("mtp.")
}

fn is_routed_moe_expert(name: &str) -> bool {
    if name.contains("shexp") || name.contains("shared_exp") {
        return false;
    }
    name.contains("_exps.") || name.contains("_exp.")
}

/// Returns `true` for tensor names matched by `blk.<N>.ffn_.*_exps.weight` (the exact pattern
/// targeted by `llama-server -ot` for per-layer MoE expert offloading).
fn is_overrideable_moe_expert_weight(name: &str) -> bool {
    if name.contains("shexp") || name.contains("shared_exp") {
        return false;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some(dot) = rest.find('.') else {
        return false;
    };
    let idx_part = &rest[..dot];
    if idx_part.is_empty() || !idx_part.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let suffix = &rest[dot + 1..];
    suffix.starts_with("ffn_") && suffix.ends_with("_exps.weight")
}

struct Header {
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
}

struct RawTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
}

#[derive(Default)]
struct RawMetadata {
    architecture: Option<String>,
    name: Option<String>,
    file_type: Option<u32>,
    block_count: Option<u32>,
    context_length: Option<u32>,
    embedding_length: Option<u32>,
    head_count: Option<u32>,
    head_count_kv_scalar: Option<u32>,
    head_count_kv_per_layer: Vec<u32>,
    key_length: Option<u32>,
    value_length: Option<u32>,
    sliding_window: Option<u32>,
    recurrent_layers: Vec<bool>,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    nextn_predict_layers: Option<u32>,
    tokenizer_model: Option<String>,
    vocab_size: Option<u64>,
    ssm_conv_kernel: Option<u32>,
    ssm_state_size: Option<u32>,
    ssm_inner_size: Option<u32>,
    ssm_group_count: Option<u32>,
    ssm_time_step_rank: Option<u32>,
}

/// Buffered, position-tracked GGUF reader that skips in-buffer data via `consume()`
/// without invalidating its 256 KiB `BufReader` buffer or issuing per-token seek syscalls.
struct GgufReader<R: Read + Seek> {
    inner: BufReader<R>,
    pos: u64,
    limit: Option<u64>,
    is_bounded_range: bool,
}

impl<R: Read + Seek> GgufReader<R> {
    fn new(inner: R, start_pos: u64, limit: Option<u64>, is_bounded_range: bool) -> Self {
        Self {
            inner: BufReader::with_capacity(256 * 1024, inner),
            pos: start_pos,
            limit,
            is_bounded_range,
        }
    }

    fn remaining_bytes(&self) -> Option<u64> {
        self.limit.map(|end| end.saturating_sub(self.pos))
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        if let Some(rem) = self.remaining_bytes() {
            if (buf.len() as u64) > rem {
                return if self.is_bounded_range {
                    Err(anyhow!(HeaderTruncated))
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "unexpected EOF reading GGUF",
                    )
                    .into())
                };
            }
        }
        match self.inner.read_exact(buf) {
            Ok(()) => {
                self.pos = self.pos.saturating_add(buf.len() as u64);
                Ok(())
            }
            Err(e) if self.is_bounded_range && e.kind() == std::io::ErrorKind::UnexpectedEof => {
                Err(anyhow!(HeaderTruncated))
            }
            Err(e) => Err(e.into()),
        }
    }

    fn skip_bytes(&mut self, mut skip: u64) -> Result<()> {
        if skip == 0 {
            return Ok(());
        }
        if let Some(end) = self.limit {
            let next = self
                .pos
                .checked_add(skip)
                .ok_or_else(|| anyhow!("GGUF skip offset overflow"))?;
            if next > end {
                return if self.is_bounded_range {
                    Err(anyhow!(HeaderTruncated))
                } else {
                    bail!("GGUF skip offset ({next}) exceeds file size ({end})");
                };
            }
        }

        // Fast path 1: entirely inside already-buffered bytes -> zero syscalls, zero buffer flush.
        let buffered = self.inner.buffer().len() as u64;
        if skip <= buffered {
            self.inner.consume(skip as usize);
            self.pos += skip;
            return Ok(());
        }

        // Fast path 2: small skip crossing a buffer boundary -> consume + fill_buf to keep
        // the 256 KiB buffer hot without issuing a seek syscall.
        if skip <= SMALL_SKIP_THRESHOLD {
            if buffered > 0 {
                self.inner.consume(buffered as usize);
                self.pos += buffered;
                skip -= buffered;
            }
            while skip > 0 {
                let avail = self.inner.fill_buf()?;
                if avail.is_empty() {
                    return if self.is_bounded_range {
                        Err(anyhow!(HeaderTruncated))
                    } else {
                        bail!("unexpected EOF while skipping GGUF bytes");
                    };
                }
                let take = (avail.len() as u64).min(skip) as usize;
                self.inner.consume(take);
                self.pos += take as u64;
                skip -= take as u64;
            }
            return Ok(());
        }

        // Fast path 3: large skip beyond current buffer -> `seek_relative` skips without reading.
        let delta = i64::try_from(skip).context("GGUF seek offset exceeds i64::MAX")?;
        self.inner.seek_relative(delta)?;
        self.pos += skip;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(buf[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_METADATA_STRING_LEN {
            bail!(
                "GGUF string exceeds {} MiB safety limit: {len}",
                MAX_METADATA_STRING_LEN / (1024 * 1024)
            );
        }
        if let Some(rem) = self.remaining_bytes() {
            if len > rem {
                return if self.is_bounded_range {
                    Err(anyhow!(HeaderTruncated))
                } else {
                    bail!("GGUF string length {len} exceeds remaining file bytes ({rem})");
                };
            }
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
    }

    #[inline]
    fn skip_string(&mut self) -> Result<()> {
        let buf = self.inner.buffer();
        if buf.len() >= 8 {
            let len = u64::from_le_bytes([
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
            ]);
            if let Some(total) = len.checked_add(8) {
                if total <= buf.len() as u64 {
                    if let Some(end) = self.limit {
                        if self.pos.saturating_add(total) > end {
                            return if self.is_bounded_range {
                                Err(anyhow!(HeaderTruncated))
                            } else {
                                bail!("GGUF string exceeds file size ({end})");
                            };
                        }
                    }
                    self.inner.consume(total as usize);
                    self.pos += total;
                    return Ok(());
                }
            }
        }
        let len = self.read_u64()?;
        self.skip_bytes(len)
    }
}

fn read_header<R: Read + Seek>(r: &mut GgufReader<R>) -> Result<Header> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic: {:?}", magic);
    }
    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version: {version} (expected 2 or 3)");
    }
    let tensor_count = r.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT {
        bail!("GGUF tensor_count {tensor_count} exceeds safety limit ({MAX_TENSOR_COUNT})");
    }
    let metadata_kv_count = r.read_u64()?;
    if metadata_kv_count > MAX_KV_COUNT {
        bail!("GGUF metadata_kv_count {metadata_kv_count} exceeds safety limit ({MAX_KV_COUNT})");
    }
    Ok(Header {
        version,
        tensor_count,
        metadata_kv_count,
    })
}

/// Scalar GGUF metadata value type IDs to fixed byte widths.
fn scalar_value_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2),     // u16, i16
        4..=6 => Some(4),     // u32, i32, f32
        10..=12 => Some(8),   // u64, i64, f64
        _ => None,
    }
}

fn read_metadata<R: Read + Seek>(r: &mut GgufReader<R>, kv_count: u64) -> Result<RawMetadata> {
    let mut meta = RawMetadata::default();
    // Temporarily store arch-prefixed keys only if architecture appears after them.
    let mut deferred_scalars: Vec<(String, u64)> = Vec::new();
    let mut deferred_bool_arrays: Vec<(String, Vec<bool>)> = Vec::new();
    let mut deferred_u32_arrays: Vec<(String, Vec<u32>)> = Vec::new();

    for _ in 0..kv_count {
        let key = r.read_string()?;
        let value_type = r.read_u32()?;

        // Read tokenizer.ggml.model (string) for draft compatibility checks.
        if key == "tokenizer.ggml.model" && value_type == 8 {
            meta.tokenizer_model = Some(r.read_string()?);
            continue;
        }
        // Always skip tokenizer.* arrays via buffered skip (only remember vocab array length).
        if key == "tokenizer.ggml.tokens" && value_type == 9 {
            let elem_type = r.read_u32()?;
            let count = r.read_u64()?;
            meta.vocab_size = Some(count);
            skip_array_elements(r, elem_type, count)?;
            continue;
        }
        if key.starts_with("tokenizer.") {
            skip_value(r, value_type)?;
            continue;
        }

        match key.as_str() {
            "general.architecture" if value_type == 8 => {
                meta.architecture = Some(r.read_string()?);
            }
            "general.name" if value_type == 8 => {
                meta.name = Some(r.read_string()?);
            }
            "general.file_type" => {
                meta.file_type = read_int_as_u32(r, &key, value_type)?;
            }
            _ if is_interested_scalar_key(&key) => {
                if let Some(v) = read_int_as_u64(r, &key, value_type)? {
                    deferred_scalars.push((key, v));
                }
            }
            _ if key.ends_with(".attention.recurrent_layers") && value_type == 9 => {
                let elem_type = r.read_u32()?;
                let count = r.read_u64()?;
                if elem_type == 7 && count <= u64::from(MAX_BLOCK_COUNT) {
                    if let Some(rem) = r.remaining_bytes() {
                        if count > rem {
                            return if r.is_bounded_range {
                                Err(anyhow!(HeaderTruncated))
                            } else {
                                bail!("GGUF recurrent_layers length {count} exceeds remaining bytes ({rem})");
                            };
                        }
                    }
                    let mut buf = vec![0u8; count as usize];
                    r.read_exact(&mut buf)?;
                    deferred_bool_arrays.push((key, buf.into_iter().map(|b| b != 0).collect()));
                } else {
                    skip_array_elements(r, elem_type, count)?;
                }
            }
            _ if key.ends_with(".attention.head_count_kv") => {
                if value_type == 9 {
                    let elem_type = r.read_u32()?;
                    let count = r.read_u64()?;
                    if count <= u64::from(MAX_BLOCK_COUNT) && scalar_value_size(elem_type).is_some()
                    {
                        let mut vals = Vec::with_capacity(count as usize);
                        for _ in 0..count {
                            if let Some(v) = read_int_as_u32(r, &key, elem_type)? {
                                vals.push(v);
                            }
                        }
                        deferred_u32_arrays.push((key, vals));
                    } else {
                        skip_array_elements(r, elem_type, count)?;
                    }
                } else if let Some(v) = read_int_as_u64(r, &key, value_type)? {
                    deferred_scalars.push((key, v));
                }
            }
            _ => {
                skip_value(r, value_type)?;
            }
        }
    }

    let prefix = meta
        .architecture
        .as_deref()
        .map(|a| format!("{a}."))
        .unwrap_or_default();

    for (key, val) in deferred_scalars {
        let suffix = if !prefix.is_empty() && key.starts_with(&prefix) {
            &key[prefix.len()..]
        } else {
            key.as_str()
        };
        let as_u32 = || -> Result<u32> {
            u32::try_from(val)
                .with_context(|| format!("metadata key '{key}' value {val} exceeds u32::MAX"))
        };
        match suffix {
            "block_count" => meta.block_count = Some(as_u32()?),
            "context_length" => meta.context_length = Some(as_u32()?),
            "embedding_length" => meta.embedding_length = Some(as_u32()?),
            "attention.head_count" => meta.head_count = Some(as_u32()?),
            "attention.head_count_kv" => meta.head_count_kv_scalar = Some(as_u32()?),
            "attention.key_length" => meta.key_length = Some(as_u32()?),
            "attention.value_length" => meta.value_length = Some(as_u32()?),
            "attention.sliding_window" => meta.sliding_window = Some(as_u32()?),
            "expert_count" => meta.expert_count = Some(as_u32()?),
            "expert_used_count" => meta.expert_used_count = Some(as_u32()?),
            "nextn_predict_layers" => meta.nextn_predict_layers = Some(as_u32()?),
            "ssm.conv_kernel" => meta.ssm_conv_kernel = Some(as_u32()?),
            "ssm.state_size" => meta.ssm_state_size = Some(as_u32()?),
            "ssm.inner_size" => meta.ssm_inner_size = Some(as_u32()?),
            "ssm.group_count" => meta.ssm_group_count = Some(as_u32()?),
            "ssm.time_step_rank" => meta.ssm_time_step_rank = Some(as_u32()?),
            _ => {}
        }
    }
    for (key, vals) in deferred_bool_arrays {
        if prefix.is_empty() || key.starts_with(&prefix) {
            meta.recurrent_layers = vals;
        }
    }
    for (key, vals) in deferred_u32_arrays {
        if prefix.is_empty() || key.starts_with(&prefix) {
            meta.head_count_kv_per_layer = vals;
        }
    }

    Ok(meta)
}

fn is_interested_scalar_key(key: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        ".block_count",
        ".context_length",
        ".embedding_length",
        ".attention.head_count",
        ".attention.key_length",
        ".attention.value_length",
        ".attention.sliding_window",
        ".expert_count",
        ".expert_used_count",
        ".nextn_predict_layers",
        ".ssm.conv_kernel",
        ".ssm.state_size",
        ".ssm.inner_size",
        ".ssm.group_count",
        ".ssm.time_step_rank",
    ];
    SUFFIXES.iter().any(|s| key.ends_with(s))
}

fn skip_metadata<R: Read + Seek>(r: &mut GgufReader<R>, kv_count: u64) -> Result<()> {
    for _ in 0..kv_count {
        r.skip_string()?;
        let value_type = r.read_u32()?;
        skip_value(r, value_type)?;
    }
    Ok(())
}

/// Iteratively skips any GGUF metadata value (including strings and arbitrarily nested arrays)
/// without recursion and without multiplying lengths for non-scalar elements.
fn skip_value<R: Read + Seek>(r: &mut GgufReader<R>, root_type: u32) -> Result<()> {
    enum Frame {
        Value(u32),
        Array {
            elem_type: u32,
            remaining: u64,
            depth: u32,
        },
    }

    let mut stack = vec![Frame::Value(root_type)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Value(ty) => {
                if let Some(sz) = scalar_value_size(ty) {
                    r.skip_bytes(sz)?;
                } else if ty == 8 {
                    r.skip_string()?;
                } else if ty == 9 {
                    let elem_type = r.read_u32()?;
                    let count = r.read_u64()?;
                    if count == 0 {
                        continue;
                    }
                    if let Some(sz) = scalar_value_size(elem_type) {
                        let skip = count.checked_mul(sz).ok_or_else(|| {
                            anyhow!("GGUF array seek overflow: count={count}, elem_size={sz}")
                        })?;
                        r.skip_bytes(skip)?;
                    } else if elem_type == 8 {
                        // Fast tight loop for string arrays (e.g. tokenizer.ggml.tokens / merges).
                        for _ in 0..count {
                            r.skip_string()?;
                        }
                    } else {
                        let depth = 1;
                        if depth > MAX_ARRAY_DEPTH {
                            bail!("GGUF array nesting exceeded max depth ({MAX_ARRAY_DEPTH})");
                        }
                        stack.push(Frame::Array {
                            elem_type,
                            remaining: count,
                            depth,
                        });
                    }
                } else {
                    bail!("unknown GGUF metadata value type: {ty}");
                }
            }
            Frame::Array {
                elem_type,
                remaining,
                depth,
            } => {
                if remaining == 0 {
                    continue;
                }
                if remaining > 1 {
                    stack.push(Frame::Array {
                        elem_type,
                        remaining: remaining - 1,
                        depth,
                    });
                }
                if elem_type == 8 {
                    r.skip_string()?;
                } else if elem_type == 9 {
                    let inner_type = r.read_u32()?;
                    let inner_count = r.read_u64()?;
                    if inner_count == 0 {
                        continue;
                    }
                    if let Some(sz) = scalar_value_size(inner_type) {
                        let skip = inner_count.checked_mul(sz).ok_or_else(|| {
                            anyhow!(
                                "GGUF nested array seek overflow: count={inner_count}, elem_size={sz}"
                            )
                        })?;
                        r.skip_bytes(skip)?;
                    } else if inner_type == 8 {
                        for _ in 0..inner_count {
                            r.skip_string()?;
                        }
                    } else {
                        let next_depth = depth + 1;
                        if next_depth > MAX_ARRAY_DEPTH {
                            bail!("GGUF array nesting exceeded max depth ({MAX_ARRAY_DEPTH})");
                        }
                        stack.push(Frame::Array {
                            elem_type: inner_type,
                            remaining: inner_count,
                            depth: next_depth,
                        });
                    }
                } else {
                    bail!("unknown GGUF array element type: {elem_type}");
                }
            }
        }
    }
    Ok(())
}

fn skip_array_elements<R: Read + Seek>(
    r: &mut GgufReader<R>,
    elem_type: u32,
    count: u64,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    if let Some(sz) = scalar_value_size(elem_type) {
        let skip = count
            .checked_mul(sz)
            .ok_or_else(|| anyhow!("GGUF array seek overflow: count={count}, elem_size={sz}"))?;
        r.skip_bytes(skip)?;
        return Ok(());
    }
    if elem_type == 8 {
        for _ in 0..count {
            r.skip_string()?;
        }
        return Ok(());
    }
    for _ in 0..count {
        skip_value(r, elem_type)?;
    }
    Ok(())
}

fn read_tensors<R: Read + Seek>(
    r: &mut GgufReader<R>,
    count: u64,
    out: &mut Vec<RawTensor>,
) -> Result<()> {
    out.reserve(count.min(100_000) as usize);
    for _ in 0..count {
        let name = r.read_string()?;
        let n_dims = r.read_u32()?;
        if n_dims > 16 {
            bail!("unreasonable tensor rank {n_dims} for '{name}'");
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.read_u64()?);
        }
        let ggml_type = r.read_u32()?;
        let _offset = r.read_u64()?;
        out.push(RawTensor {
            name,
            dims,
            ggml_type,
        });
    }
    Ok(())
}

fn read_int_as_u32<R: Read + Seek>(
    r: &mut GgufReader<R>,
    key: &str,
    value_type: u32,
) -> Result<Option<u32>> {
    match read_int_as_u64(r, key, value_type)? {
        Some(v) => Ok(Some(u32::try_from(v).with_context(|| {
            format!("metadata key '{key}' value {v} exceeds u32::MAX")
        })?)),
        None => Ok(None),
    }
}

fn read_int_as_u64<R: Read + Seek>(
    r: &mut GgufReader<R>,
    key: &str,
    value_type: u32,
) -> Result<Option<u64>> {
    let val = match value_type {
        0 => Some(u64::from(r.read_u8()?)),
        1 => {
            let v = r.read_u8()? as i8;
            if v < 0 {
                bail!("metadata key '{key}' has negative i8 value: {v}");
            }
            Some(v as u64)
        }
        2 => Some(u64::from(r.read_u16()?)),
        3 => {
            let v = r.read_u16()? as i16;
            if v < 0 {
                bail!("metadata key '{key}' has negative i16 value: {v}");
            }
            Some(v as u64)
        }
        4 => Some(u64::from(r.read_u32()?)),
        5 => {
            let v = r.read_u32()? as i32;
            if v < 0 {
                bail!("metadata key '{key}' has negative i32 value: {v}");
            }
            Some(v as u64)
        }
        10 => Some(r.read_u64()?),
        11 => {
            let v = r.read_u64()? as i64;
            if v < 0 {
                bail!("metadata key '{key}' has negative i64 value: {v}");
            }
            Some(v as u64)
        }
        _ => {
            skip_value(r, value_type)?;
            None
        }
    };
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_i32(buf: &mut Vec<u8>, k: &str, v: i32) {
        write_str(buf, k);
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_u64(buf: &mut Vec<u8>, k: &str, v: u64) {
        write_str(buf, k);
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_i64(buf: &mut Vec<u8>, k: &str, v: i64) {
        write_str(buf, k);
        buf.extend_from_slice(&11u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
        write_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    }

    fn write_kv_u32_array(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_kv_nested_str_arrays(buf: &mut Vec<u8>, k: &str, outer: &[&[&str]]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // outer array
        buf.extend_from_slice(&9u32.to_le_bytes()); // elem type = array
        buf.extend_from_slice(&(outer.len() as u64).to_le_bytes());
        for inner in outer {
            buf.extend_from_slice(&8u32.to_le_bytes()); // string
            buf.extend_from_slice(&(inner.len() as u64).to_le_bytes());
            for s in *inner {
                write_str(buf, s);
            }
        }
    }

    fn write_kv_bool_array(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&7u32.to_le_bytes()); // bool
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    }

    fn write_kv_str_array(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            write_str(buf, s);
        }
    }

    fn write_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, off: u64) {
        write_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    fn build_gguf(
        version: u32,
        kv_count: u64,
        kv: &[u8],
        tensor_count: u64,
        tensors: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&tensor_count.to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(kv);
        out.extend_from_slice(tensors);
        out
    }

    #[test]
    fn parses_dense_gguf_and_skips_tokenizer_vocab() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("llama-8b-test.gguf");

        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "llama");
        write_kv_str(&mut kv, "general.name", "Llama-Test-8B");
        write_kv_u32(&mut kv, "llama.block_count", 32);
        write_kv_u32(&mut kv, "llama.context_length", 131072);
        write_kv_u32(&mut kv, "llama.embedding_length", 4096);
        write_kv_u32(&mut kv, "llama.attention.head_count", 32);
        write_kv_u32(&mut kv, "llama.attention.head_count_kv", 8);
        let vocab: Vec<&str> = vec!["tok"; 1024];
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &vocab);

        let mut tensors = Vec::new();
        write_tensor_info(&mut tensors, "token_embd.weight", &[4096, 1024], 8, 0); // Q8_0
        write_tensor_info(&mut tensors, "blk.0.attn_q.weight", &[4096, 4096], 12, 0); // Q4_K
        write_tensor_info(&mut tensors, "output.weight", &[4096, 1024], 14, 0); // Q6_K

        let bytes = build_gguf(3, 8, &kv, 3, &tensors);
        let mut f = File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();

        let info = GgufModelInfo::parse(&path).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.architecture, "llama");
        assert_eq!(info.name.as_deref(), Some("Llama-Test-8B"));
        assert_eq!(info.block_count, 32);
        assert_eq!(info.kv_layer_count(), 32);
        assert_eq!(info.key_length, 128);
        assert_eq!(info.value_length, 128);
        assert_eq!(info.vocab_size, Some(1024));
        assert_eq!(info.kv_elements_per_token(), (32 * 8 * 128, 32 * 8 * 128));
        assert_eq!(info.token_embd_bytes, (4096 / 32) * 34 * 1024);
        assert_eq!(info.dense_layer_bytes, (4096 / 256) * 144 * 4096);
        assert_eq!(info.output_bytes, (4096 / 256) * 210 * 1024);
        assert_eq!(info.moe_expert_bytes, 0);
        assert!(!info.is_moe());
    }

    #[test]
    fn parses_split_hybrid_moe_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let s1 = dir.path().join("qwen4-test-00001-of-00002.gguf");
        let s2 = dir.path().join("qwen4-test-00002-of-00002.gguf");

        let mut kv1 = Vec::new();
        write_kv_str(&mut kv1, "general.architecture", "qwen4exp");
        write_kv_u32(&mut kv1, "qwen4exp.block_count", 4);
        write_kv_u32(&mut kv1, "qwen4exp.context_length", 65536);
        write_kv_u32(&mut kv1, "qwen4exp.embedding_length", 2048);
        write_kv_u32(&mut kv1, "qwen4exp.attention.head_count", 16);
        write_kv_u32(&mut kv1, "qwen4exp.attention.head_count_kv", 2);
        write_kv_u32(&mut kv1, "qwen4exp.attention.key_length", 256);
        write_kv_u32(&mut kv1, "qwen4exp.attention.value_length", 256);
        write_kv_u32(&mut kv1, "qwen4exp.expert_count", 256);
        write_kv_u32(&mut kv1, "qwen4exp.expert_used_count", 8);
        write_kv_bool_array(
            &mut kv1,
            "qwen4exp.attention.recurrent_layers",
            &[true, true, true, false],
        );

        let mut t1 = Vec::new();
        write_tensor_info(
            &mut t1,
            "blk.0.ffn_gate_exps.weight",
            &[2048, 512, 256],
            17,
            0,
        ); // IQ2_XS
        write_tensor_info(&mut t1, "blk.0.ffn_gate_shexp.weight", &[2048, 512], 8, 0); // shared -> dense!
        write_tensor_info(&mut t1, "blk.3.attn_q.weight", &[2048, 4096], 8, 0); // Q8_0

        let mut t2 = Vec::new();
        write_tensor_info(&mut t2, "per_layer_token_embd.weight", &[128, 1024], 20, 0); // IQ4_NL

        fs::write(&s1, build_gguf(3, 11, &kv1, 3, &t1)).unwrap();
        fs::write(&s2, build_gguf(3, 0, &[], 1, &t2)).unwrap();

        // Pass directory to test resolve_model_entry + split discovery
        let info = GgufModelInfo::parse(dir.path()).unwrap();
        assert_eq!(info.shards.len(), 2);
        assert!(info.is_moe());
        assert_eq!(info.kv_layer_count(), 1);
        assert_eq!(info.recurrent_layer_count(), 3);
        assert_eq!(info.kv_elements_per_token(), (2 * 256, 2 * 256));
        assert_eq!(info.moe_expert_bytes, (2048 / 256) * 74 * 512 * 256);
        assert_eq!(info.per_layer_embd_bytes, (128 / 32) * 18 * 1024);
        assert_eq!(
            info.dense_layer_bytes,
            (2048 / 32) * 34 * 512 + (2048 / 32) * 34 * 4096
        );
        assert_eq!(info.moe_layer_bytes.get(&0), Some(&info.moe_expert_bytes));
        assert_eq!(info.unindexed_moe_bytes(), 0);
    }

    #[test]
    fn indexes_non_uniform_moe_layer_bytes_and_preserves_invariant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("moe-non-uniform.gguf");

        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "qwen4exp");
        write_kv_u32(&mut kv, "qwen4exp.block_count", 4);
        write_kv_u32(&mut kv, "qwen4exp.context_length", 32768);
        write_kv_u32(&mut kv, "qwen4exp.embedding_length", 2048);
        write_kv_u32(&mut kv, "qwen4exp.attention.head_count", 16);
        write_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", 2);
        write_kv_u32(&mut kv, "qwen4exp.expert_count", 64);

        let mut t = Vec::new();
        // blk.0 and blk.3 are 2x larger than blk.1 and blk.2 (Q8_0: 34 B per 32 elems).
        write_tensor_info(&mut t, "blk.0.ffn_gate_exps.weight", &[256, 200], 8, 0);
        write_tensor_info(&mut t, "blk.1.ffn_gate_exps.weight", &[256, 100], 8, 0);
        write_tensor_info(&mut t, "blk.2.ffn_up_exps.weight", &[256, 100], 8, 0);
        write_tensor_info(&mut t, "blk.3.ffn_down_exps.weight", &[256, 200], 8, 0);
        // Shared expert must stay in dense_layer_bytes and out of moe_layer_bytes.
        write_tensor_info(&mut t, "blk.0.ffn_gate_shexp.weight", &[256, 50], 8, 0);
        // Non-overrideable routed expert tensor stays counted as unindexed_moe_bytes.
        write_tensor_info(&mut t, "blk.1.ffn_custom_exp.weight", &[256, 10], 8, 0);

        fs::write(&path, build_gguf(3, 7, &kv, 6, &t)).unwrap();
        let info = GgufModelInfo::parse(&path).unwrap();

        let unit = (256u64 / 32) * 34;
        assert_eq!(info.moe_layer_bytes.len(), 4);
        assert_eq!(info.moe_layer_bytes[&0], 200 * unit);
        assert_eq!(info.moe_layer_bytes[&1], 100 * unit);
        assert_eq!(info.moe_layer_bytes[&2], 100 * unit);
        assert_eq!(info.moe_layer_bytes[&3], 200 * unit);
        assert_eq!(info.unindexed_moe_bytes(), 10 * unit);
        assert_eq!(info.dense_layer_bytes, 50 * unit);
        let indexed_sum: u64 = info.moe_layer_bytes.values().copied().sum();
        assert_eq!(
            indexed_sum + info.unindexed_moe_bytes(),
            info.moe_expert_bytes
        );
    }

    #[test]
    fn separates_mtp_layer_from_moe_layer_bytes_without_losing_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen4-mtp-test.gguf");

        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "qwen4exp");
        write_kv_u32(&mut kv, "qwen4exp.block_count", 3);
        write_kv_u32(&mut kv, "qwen4exp.context_length", 32768);
        write_kv_u32(&mut kv, "qwen4exp.embedding_length", 2048);
        write_kv_u32(&mut kv, "qwen4exp.attention.head_count", 16);
        write_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", 2);
        write_kv_u32(&mut kv, "qwen4exp.expert_count", 64);
        write_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1);

        let mut t = Vec::new();
        write_tensor_info(&mut t, "blk.0.ffn_gate_exps.weight", &[256, 100], 8, 0);
        write_tensor_info(&mut t, "blk.1.ffn_gate_exps.weight", &[256, 100], 8, 0);
        // Layer 2 is MTP/nextn: its experts + nextn projection MUST go to mtp_bytes, not moe_layer_bytes!
        write_tensor_info(&mut t, "blk.2.ffn_gate_exps.weight", &[256, 150], 8, 0);
        write_tensor_info(&mut t, "blk.2.nextn.eh_proj.weight", &[256, 20], 8, 0);
        write_tensor_info(&mut t, "blk.2.attn_q.weight", &[256, 10], 8, 0);

        fs::write(&path, build_gguf(3, 8, &kv, 5, &t)).unwrap();
        let info = GgufModelInfo::parse(&path).unwrap();

        let unit = (256u64 / 32) * 34;
        assert!(info.has_mtp);
        assert_eq!(info.mtp_layer_indices, vec![2]);
        assert_eq!(info.mtp_bytes, (150 + 20 + 10) * unit);
        assert_eq!(info.moe_layer_bytes.len(), 2);
        assert!(info.moe_layer_bytes.contains_key(&0));
        assert!(info.moe_layer_bytes.contains_key(&1));
        assert!(!info.moe_layer_bytes.contains_key(&2));
        assert_eq!(info.moe_expert_bytes, 200 * unit);
        assert_eq!(
            info.dense_layer_bytes
                + info.moe_expert_bytes
                + info.mtp_bytes
                + info.token_embd_bytes
                + info.per_layer_embd_bytes
                + info.output_bytes
                + info.other_bytes,
            info.total_weights_bytes
        );
    }

    #[test]
    fn parses_split_filename_patterns() {
        assert_eq!(
            parse_split_filename("Model-00001-of-00003.gguf"),
            Some(("Model", 1, 3))
        );
        assert_eq!(parse_split_filename("single.gguf"), None);
        assert_eq!(parse_split_filename("bad-00004-of-00003.gguf"), None);
    }

    #[test]
    fn parses_explicit_head_dims_int32_uint64_bool_and_nested_skip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3-edge.gguf");

        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "qwen3");
        write_kv_bool(&mut kv, "custom.flag_true", true); // must skip exactly 1 byte!
        write_kv_nested_str_arrays(&mut kv, "custom.nested", &[&["ab", "cde"], &["f"]]);
        write_kv_i32(&mut kv, "qwen3.block_count", 4);
        write_kv_u64(&mut kv, "qwen3.context_length", 131072);
        write_kv_i64(&mut kv, "qwen3.embedding_length", 2048);
        write_kv_u32(&mut kv, "qwen3.attention.head_count", 16);
        write_kv_u32_array(&mut kv, "qwen3.attention.head_count_kv", &[0, 4, 0, 2]);
        // Non-standard explicit head_dim K != V != n_embd / n_head (128)
        write_kv_u32(&mut kv, "qwen3.attention.key_length", 256);
        write_kv_i32(&mut kv, "qwen3.attention.value_length", 128);
        write_kv_i32(&mut kv, "qwen3.expert_count", 8);
        write_kv_str(&mut kv, "tokenizer.ggml.model", "gpt2");
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &["a", "bb", "ccc"]);

        let mut tensors = Vec::new();
        write_tensor_info(&mut tensors, "blk.1.attn_q.weight", &[2048, 2048], 8, 0);

        fs::write(&path, build_gguf(3, 13, &kv, 1, &tensors)).unwrap();

        let info = GgufModelInfo::parse(&path).unwrap();
        assert_eq!(info.block_count, 4);
        assert_eq!(info.context_length, 131072);
        assert_eq!(info.embedding_length, 2048);
        assert_eq!(info.key_length, 256);
        assert_eq!(info.value_length, 128);
        assert_eq!(info.expert_count, 8);
        assert_eq!(info.tokenizer_model.as_deref(), Some("gpt2"));
        assert_eq!(info.vocab_size, Some(3));
        // Hybrid head_count_kv with zeros: only layers 1 and 3 hold KV cache!
        assert_eq!(info.head_count_kv_per_layer, vec![0, 4, 0, 2]);
        assert_eq!(info.kv_layer_count(), 2);
        assert_eq!(info.kv_elements_per_token(), ((4 + 2) * 256, (4 + 2) * 128));
    }

    #[test]
    fn rejects_negative_signed_int_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad-neg.gguf");
        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "llama");
        write_kv_i32(&mut kv, "llama.block_count", -1);
        fs::write(&path, build_gguf(3, 2, &kv, 0, &[])).unwrap();
        let err = format!("{:#}", GgufModelInfo::parse(&path).unwrap_err());
        assert!(err.contains("negative"), "unexpected error: {err}");
    }

    #[test]
    fn sums_split_shards_and_errors_on_missing_shard() {
        let dir = tempfile::tempdir().unwrap();
        let s1 = dir.path().join("model-01-of-02.gguf");
        let s2 = dir.path().join("model-02-of-02.gguf");
        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "llama");
        write_kv_u32(&mut kv, "llama.block_count", 2);
        let mut t1 = Vec::new();
        write_tensor_info(&mut t1, "blk.0.attn_q.weight", &[256, 256], 8, 0);
        let mut t2 = Vec::new();
        write_tensor_info(&mut t2, "blk.1.attn_q.weight", &[256, 256], 8, 0);

        let b1 = build_gguf(3, 2, &kv, 1, &t1);
        let b2 = build_gguf(3, 0, &[], 1, &t2);
        fs::write(&s1, &b1).unwrap();

        // Missing shard 2 must fail rather than silently undercount model weight.
        assert!(GgufModelInfo::parse(&s1).is_err());

        fs::write(&s2, &b2).unwrap();
        let info = GgufModelInfo::parse(&s1).unwrap();
        assert_eq!(info.shards.len(), 2);
        assert_eq!(info.file_size_bytes, (b1.len() + b2.len()) as u64);
        assert_eq!(info.dense_layer_bytes, 2 * (256 / 32) * 34 * 256);
    }
}
