//! 2-phase tier-aware coordinate search-space generator over `solver.rs` for Dense and MoE models.

use std::collections::HashSet;

use crate::config::{KvCacheType, MoeStrategy, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::hardware::VramTier;
use crate::host::HostInfo;
use crate::solver::{compute_auto_threads, kv_cache_bytes, MmprojSpec, OffloadStrategy, MIB};
use crate::tuner::tier_policy::{detect_windows_wddm, TierTuningPolicy};
use crate::tuner::types::{bytes_to_mb, CandidatePhase, CandidatePlan, TuningBudget, TuningConfig};
use crate::vram::VramInfo;

/// Backend CLI flags supported by the target executable (from `doctor::probe_backend_binary`).
#[derive(Debug, Clone, Copy)]
pub struct BackendCapabilities {
    pub supports_moe_cache: bool,
    pub supports_mtp: bool,
    pub supports_fa: bool,
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            supports_moe_cache: true,
            supports_mtp: true,
            supports_fa: true,
        }
    }
}

/// Evaluates a candidate [`TuningConfig`] via `solver.rs` and returns a [`CandidatePlan`]
/// annotated with predicted VRAM/RAM, host-RAM swap risk, and safety status.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_candidate(
    index: usize,
    phase: CandidatePhase,
    label: impl Into<String>,
    tuning: TuningConfig,
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    base_cfg: &SolverConfig,
) -> CandidatePlan {
    let plan = tuning.build_plan(model, draft, mmproj, vram, host, base_cfg);
    let predicted_vram_mb = bytes_to_mb(plan.memory.total_projected_bytes);
    let predicted_ram_offload_mb = bytes_to_mb(plan.host_offload_bytes);

    let tier = VramTier::from_vram_bytes(vram.total_bytes);
    let policy = TierTuningPolicy::for_tier(
        tier,
        detect_windows_wddm(),
        host.total_ram_bytes / MIB,
    );
    let free_ram_mb = bytes_to_mb(host.available_ram_bytes);
    let high_ram_pressure = policy.is_high_ram_pressure(predicted_ram_offload_mb, free_ram_mb);

    let mut safe_memory = true;
    let mut prune_reason = None;
    if plan.memory.headroom_after_load_bytes < 0 {
        safe_memory = false;
        prune_reason = Some(format!(
            "projected VRAM ({predicted_vram_mb:.0} MiB) exceeds safe budget (headroom {:.0} MiB)",
            plan.memory.headroom_after_load_bytes as f64 / MIB as f64
        ));
    } else if base_cfg.strict_gpu && !plan.strict_gpu_satisfied {
        safe_memory = false;
        prune_reason = Some("strict_gpu constraint not satisfied".to_string());
    }

    CandidatePlan {
        index,
        phase,
        label: label.into(),
        tuning,
        predicted_vram_mb,
        predicted_ram_offload_mb,
        safe_memory,
        prune_reason,
        high_ram_pressure,
        prediction: None,
    }
}

/// Generates Candidate #0 (Baseline) + Phase 1 coarse memory/offload candidates using [`TierTuningPolicy`].
#[allow(clippy::too_many_arguments)]
pub fn generate_phase1_candidates(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    base_cfg: &SolverConfig,
    caps: BackendCapabilities,
    budget: TuningBudget,
    seen: &mut HashSet<TuningConfig>,
) -> Vec<CandidatePlan> {
    let tier = VramTier::from_vram_bytes(vram.total_bytes);
    let policy = TierTuningPolicy::for_tier(
        tier,
        detect_windows_wddm(),
        host.total_ram_bytes / MIB,
    );

    let base_plan =
        crate::solver::solve_with_options(model, draft, mmproj, vram, host, base_cfg);
    let baseline = TuningConfig::from_solve_result(&base_plan, base_cfg, host);
    let mut out = Vec::new();

    seen.insert(baseline.clone());
    out.push(evaluate_candidate(
        0,
        CandidatePhase::Baseline,
        "baseline",
        baseline.clone(),
        model,
        draft,
        mmproj,
        vram,
        host,
        base_cfg,
    ));

    let push_if_new = |out: &mut Vec<CandidatePlan>,
                       seen: &mut HashSet<TuningConfig>,
                       label: String,
                       cand: TuningConfig| {
        if !seen.insert(cand.clone()) {
            return;
        }
        let idx = out.len();
        out.push(evaluate_candidate(
            idx,
            CandidatePhase::Phase1Coarse,
            label,
            cand,
            model,
            draft,
            mmproj,
            vram,
            host,
            base_cfg,
        ));
    };

    let safety_bytes = base_cfg.safety_margin_mb.saturating_mul(MIB);
    let has_extra_vram_headroom =
        base_plan.memory.headroom_after_load_bytes >= safety_bytes as i64;

    if model.is_moe() && !model.moe_layer_bytes.is_empty() {
        let total_moe = model.moe_layer_bytes.len() as u32;
        let base_moe = base_plan.gpu_moe_layers;
        let cpu_moe = total_moe.saturating_sub(base_moe);

        // Optional early q4_0 KV prioritization on Entry 4 GB.
        let try_moe_q4_kv = |out: &mut Vec<CandidatePlan>, seen: &mut HashSet<TuningConfig>| {
            if baseline.kv_cache_k != KvCacheType::Q4_0 && caps.supports_fa {
                let mut q4_cfg = base_cfg.clone();
                q4_cfg.kv_cache_preferences = vec![KvCacheType::Q4_0];
                let q4_plan =
                    crate::solver::solve_with_options(model, draft, mmproj, vram, host, &q4_cfg);
                let frees_layer = q4_plan.gpu_moe_layers > base_moe;
                let compare_kv_anyway =
                    policy.compare_moekv_q8_vs_q4 && q4_plan.gpu_moe_layers >= base_moe;
                if frees_layer || compare_kv_anyway {
                    let c = TuningConfig::from_solve_result(&q4_plan, &q4_cfg, host);
                    push_if_new(
                        out,
                        seen,
                        format!("kv=q4_0/q4_0 (gpu_moe={})", q4_plan.gpu_moe_layers),
                        c,
                    );
                }
            }
        };

        if policy.prioritize_q4_kv {
            try_moe_q4_kv(&mut out, seen);
        }

        // 1. gpu_moe_layers around baseline using tier policy (e.g. -1/-2 on 10–12 GB).
        let mut offsets: Vec<i32> = policy.moe_layer_offsets.clone();
        if has_extra_vram_headroom {
            offsets.insert(0, 1);
            if matches!(budget, TuningBudget::Deep) {
                offsets.insert(1, 2);
            }
        }
        for delta in offsets {
            let next_i = i32::try_from(base_moe).unwrap_or(0) + delta;
            if next_i >= 0 && (next_i as u32) <= total_moe && (next_i as u32) != base_moe {
                let mut c = baseline.clone();
                c.moe_strategy = Some(MoeStrategy::StaticPartial);
                c.gpu_moe_layers = Some(next_i as u32);
                c.moe_cache_mib = None;
                push_if_new(&mut out, seen, format!("gpu_moe={next_i}"), c);
            }
        }

        // 2. moe_strategy comparison (StaticPartial vs Hybrid / DynamicCache) when offloading & supported.
        if base_plan.host_offload_bytes > 0 && caps.supports_moe_cache {
            let mut hybrid_cfg = base_cfg.clone();
            hybrid_cfg.moe_strategy = MoeStrategy::Hybrid;
            let hybrid_plan = crate::solver::solve_with_options(
                model,
                draft,
                mmproj,
                vram,
                host,
                &hybrid_cfg,
            );
            if hybrid_plan.moe_cache_mib.is_some() {
                let c = TuningConfig::from_solve_result(&hybrid_plan, &hybrid_cfg, host);
                push_if_new(&mut out, seen, "moe=hybrid".to_string(), c);
            }

            if matches!(budget, TuningBudget::Deep)
                || baseline.moe_strategy != Some(MoeStrategy::DynamicCache)
            {
                let mut dyn_cfg = base_cfg.clone();
                dyn_cfg.moe_strategy = MoeStrategy::DynamicCache;
                let dyn_plan = crate::solver::solve_with_options(
                    model,
                    draft,
                    mmproj,
                    vram,
                    host,
                    &dyn_cfg,
                );
                if dyn_plan.moe_cache_mib.is_some() {
                    let c = TuningConfig::from_solve_result(&dyn_plan, &dyn_cfg, host);
                    push_if_new(&mut out, seen, "moe=dynamic_cache".to_string(), c);
                }
            }
        }

        // 3. KV quantization q8_0 vs q4_0 (if not already prioritized above).
        if !policy.prioritize_q4_kv {
            try_moe_q4_kv(&mut out, seen);
        }

        // 4. High-end focus: f16 KV check when headroom permits.
        if policy.focus_mtp_and_all_gpu && baseline.kv_cache_k != KvCacheType::F16 {
            let f16_kv =
                kv_cache_bytes(model, KvCacheType::F16, base_plan.ctx_size, base_plan.parallel);
            let extra = f16_kv.saturating_sub(base_plan.memory.kv_cache_bytes);
            if (extra as i64) <= base_plan.memory.headroom_after_load_bytes {
                let mut c = baseline.clone();
                c.kv_cache_k = KvCacheType::F16;
                c.kv_cache_v = KvCacheType::F16;
                push_if_new(&mut out, seen, "kv=f16/f16".to_string(), c);
            }
        }

        // 5. MTP speculative decoding.
        if caps.supports_mtp {
            let allow_mtp_trial = cpu_moe == 0
                || policy.focus_mtp_and_all_gpu
                || (matches!(budget, TuningBudget::Deep) && has_extra_vram_headroom);
            if allow_mtp_trial {
                let mut c = baseline.clone();
                c.enable_mtp = !baseline.enable_mtp;
                push_if_new(
                    &mut out,
                    seen,
                    format!("mtp={}", if c.enable_mtp { "on" } else { "off" }),
                    c,
                );
            }
        }
    } else {
        // Dense model Phase 1 search space.
        let try_dense_q4_kv = |out: &mut Vec<CandidatePlan>, seen: &mut HashSet<TuningConfig>| {
            if baseline.kv_cache_k != KvCacheType::Q4_0 && caps.supports_fa {
                let mut q4_cfg = base_cfg.clone();
                q4_cfg.kv_cache_preferences = vec![KvCacheType::Q4_0];
                let q4_plan =
                    crate::solver::solve_with_options(model, draft, mmproj, vram, host, &q4_cfg);
                if q4_plan.ngl > base_plan.ngl || policy.prioritize_q4_kv {
                    let c = TuningConfig::from_solve_result(&q4_plan, &q4_cfg, host);
                    push_if_new(
                        out,
                        seen,
                        format!("kv=q4_0/q4_0 (ngl={})", q4_plan.ngl),
                        c,
                    );
                }
            }
        };

        // On Entry 4 GB, prioritize q4_0/q4_0 KV before layer-offset probes.
        if policy.prioritize_q4_kv {
            try_dense_q4_kv(&mut out, seen);
        }

        if let OffloadStrategy::PartialLayers {
            gpu_layers,
            total_layers,
        } = base_plan.strategy
        {
            let mut targets = Vec::new();
            for &delta in &policy.dense_ngl_offsets {
                if delta > 0 {
                    if has_extra_vram_headroom && gpu_layers < total_layers {
                        let next_ngl =
                            (i64::from(gpu_layers) + i64::from(delta)).clamp(0, i64::from(total_layers + 1))
                                as u32;
                        if next_ngl != gpu_layers {
                            targets.push((next_ngl, format!("ngl={next_ngl}")));
                        }
                    }
                } else {
                    let next_ngl = i64::from(gpu_layers) + i64::from(delta);
                    if next_ngl >= 0 && (next_ngl as u32) != gpu_layers {
                        let n = next_ngl as u32;
                        targets.push((n, format!("ngl={n}")));
                    }
                }
            }

            // Test pure CPU-only (`ngl = 0`) when GPU layer ratio is below the tier's PCIe break-even floor.
            if policy.should_probe_cpu_only(gpu_layers, total_layers) {
                targets.push((0, "ngl=0 (cpu-only)".to_string()));
            }

            for (ngl, label) in targets {
                let mut c = baseline.clone();
                c.gpu_layers = Some(ngl);
                push_if_new(&mut out, seen, label, c);
            }
        }

        // KV cache alternatives.
        let kv_cur = baseline.kv_cache_k;
        if kv_cur != KvCacheType::F16 {
            let f16_kv =
                kv_cache_bytes(model, KvCacheType::F16, base_plan.ctx_size, base_plan.parallel);
            let cur_kv = base_plan.memory.kv_cache_bytes;
            let extra = f16_kv.saturating_sub(cur_kv);
            if (extra as i64) <= base_plan.memory.headroom_after_load_bytes {
                let mut c = baseline.clone();
                c.kv_cache_k = KvCacheType::F16;
                c.kv_cache_v = KvCacheType::F16;
                push_if_new(&mut out, seen, "kv=f16/f16".to_string(), c);
            }
        }
        if !policy.prioritize_q4_kv {
            try_dense_q4_kv(&mut out, seen);
        }

        // Flash Attention toggle (Deep always, Quick only for AllGpu or older GPUs CC < 8.0).
        let is_old_gpu = vram
            .compute_capability
            .is_some_and(|(major, _)| major < 8);
        let try_fa_toggle = matches!(budget, TuningBudget::Deep)
            || matches!(base_plan.strategy, OffloadStrategy::AllGpu)
            || is_old_gpu;
        if try_fa_toggle && caps.supports_fa && !baseline.kv_cache_k.requires_flash_attn() {
            let mut c = baseline.clone();
            c.flash_attention = !baseline.flash_attention;
            push_if_new(
                &mut out,
                seen,
                format!("fa={}", if c.flash_attention { "on" } else { "off" }),
                c,
            );
        }
    }

    out
}

/// Generates Phase 2 fine-tuning candidates (threads & tier-aware batch sizes) around the Phase 1 winner.
#[allow(clippy::too_many_arguments)]
pub fn generate_phase2_candidates(
    phase1_winner: &TuningConfig,
    start_index: usize,
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    base_cfg: &SolverConfig,
    budget: TuningBudget,
    seen: &mut HashSet<TuningConfig>,
) -> Vec<CandidatePlan> {
    let tier = VramTier::from_vram_bytes(vram.total_bytes);
    let policy = TierTuningPolicy::for_tier(
        tier,
        detect_windows_wddm(),
        host.total_ram_bytes / MIB,
    );

    let mut out = Vec::new();
    let phys = host.physical_cores.max(1);
    let (auto_t, auto_tb) = compute_auto_threads(host);
    let tb = phase1_winner.threads_batch.max(auto_tb).max(phys);

    let thread_points = [
        (phys, tb),
        (auto_t.min(tb), tb),
        (auto_t.saturating_add(2).min(tb), tb),
    ];

    let batch_points: Vec<u32> = match budget {
        TuningBudget::Quick => {
            if policy.batch_candidates.len() >= 3 {
                vec![
                    policy.batch_candidates[0],
                    policy.batch_candidates[policy.batch_candidates.len() - 1],
                ]
            } else {
                policy.batch_candidates.clone()
            }
        }
        TuningBudget::Deep => policy.batch_candidates.clone(),
    };

    let mut next_idx = start_index;
    for (t_gen, t_batch) in thread_points {
        let mut c = phase1_winner.clone();
        c.threads_gen = t_gen;
        c.threads_batch = t_batch;
        if seen.insert(c.clone()) {
            out.push(evaluate_candidate(
                next_idx,
                CandidatePhase::Phase2Fine,
                format!("threads={t_gen}/{t_batch}"),
                c,
                model,
                draft,
                mmproj,
                vram,
                host,
                base_cfg,
            ));
            next_idx += 1;
        }
    }

    for b in batch_points {
        let mut c = phase1_winner.clone();
        c.batch_size = b;
        c.ubatch_size = Some(c.ubatch_size.unwrap_or(256).min(b));
        if seen.insert(c.clone()) {
            out.push(evaluate_candidate(
                next_idx,
                CandidatePhase::Phase2Fine,
                format!("batch={b}"),
                c,
                model,
                draft,
                mmproj,
                vram,
                host,
                base_cfg,
            ));
            next_idx += 1;
        }
    }

    out
}

/// Reserves at least 2 trial slots for Phase 2 (threads & batch size) when `max_trials >= 4`.
/// Includes Baseline `#0` inside the Phase 1 cap.
pub fn phase1_trial_cap(max_trials: usize) -> usize {
    if max_trials >= 4 {
        max_trials - 2
    } else {
        max_trials.max(1)
    }
}

/// Builds a dry-run preview of Phase 1 + Phase 2 candidates (Phase 2 previewed on Baseline
/// as tentative Phase 1 winner), reserving at least 2 slots for Phase 2 when `max_trials >= 4`.
#[allow(clippy::too_many_arguments)]
pub fn plan_dry_candidates(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    base_cfg: &SolverConfig,
    caps: BackendCapabilities,
    budget: TuningBudget,
    max_trials: usize,
) -> Vec<CandidatePlan> {
    let cap = max_trials.max(1);
    let p1_cap = phase1_trial_cap(cap);
    let mut seen = HashSet::new();
    let mut plan = generate_phase1_candidates(
        model, draft, mmproj, vram, host, base_cfg, caps, budget, &mut seen,
    );
    plan.truncate(p1_cap);
    if plan.len() < cap {
        if let Some(base_tuning) = plan.first().map(|c| c.tuning.clone()) {
            let mut p2 = generate_phase2_candidates(
                &base_tuning,
                plan.len(),
                model,
                draft,
                mmproj,
                vram,
                host,
                base_cfg,
                budget,
                &mut seen,
            );
            for cand in &mut p2 {
                cand.label = format!("{} (on P1 winner)", cand.label);
            }
            plan.extend(p2);
        }
    }
    plan.truncate(cap);
    for (i, cand) in plan.iter_mut().enumerate() {
        cand.index = i;
    }
    plan
}
