//! Pure-Rust weighted Ridge regression (`11 × 11` normal equations with bias term)
//! solved via Gaussian elimination with partial pivoting.

/// Number of input features consumed by Ridge regression.
pub const RIDGE_DIM: usize = 13;
/// Augmented dimension including the unregularized bias/intercept term.
pub const AUG_DIM: usize = RIDGE_DIM + 1;
/// Minimum number of relevant samples required to fit a Ridge model.
pub const MIN_RIDGE_SAMPLES: usize = 8;
/// Minimum cumulative similarity weight required to fit a Ridge model.
pub const MIN_RIDGE_WEIGHT_SUM: f64 = 2.5;

/// Fitted weighted linear model with L2 regularization.
#[derive(Debug, Clone)]
pub struct WeightedRidgeModel {
    /// Coefficients for features `0..RIDGE_DIM`, plus intercept at `weights[RIDGE_DIM]`.
    pub weights: [f64; AUG_DIM],
    pub lambda: f64,
    pub in_sample_rmse: f64,
    pub sample_count: usize,
}

impl WeightedRidgeModel {
    /// Fits `(X^T W X + λ I) w = X^T W y` where `samples` are `(features, target, weight)`.
    ///
    /// Returns `None` if there are fewer than [`MIN_RIDGE_SAMPLES`] valid samples, insufficient
    /// weight mass, or if the linear system is numerically singular.
    pub fn fit(samples: &[([f64; RIDGE_DIM], f64, f64)], lambda: f64) -> Option<Self> {
        if samples.len() < MIN_RIDGE_SAMPLES {
            return None;
        }
        let eff_lambda = if lambda.is_finite() && lambda > 0.0 {
            lambda
        } else {
            1e-2
        };

        let mut xtx = [[0.0f64; AUG_DIM]; AUG_DIM];
        let mut xty = [0.0f64; AUG_DIM];
        let mut weight_sum = 0.0f64;
        let mut valid_count = 0usize;

        for (x_raw, y, w) in samples {
            if !y.is_finite() || !w.is_finite() || *w <= 0.0 {
                continue;
            }
            if x_raw.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let mut x = [0.0f64; AUG_DIM];
            x[..RIDGE_DIM].copy_from_slice(x_raw);
            x[RIDGE_DIM] = 1.0;

            weight_sum += *w;
            valid_count += 1;

            for i in 0..AUG_DIM {
                let wx_i = *w * x[i];
                xty[i] += wx_i * *y;
                for j in i..AUG_DIM {
                    xtx[i][j] += wx_i * x[j];
                }
            }
        }

        if valid_count < MIN_RIDGE_SAMPLES || weight_sum < MIN_RIDGE_WEIGHT_SUM {
            return None;
        }

        // Symmetrize and add Ridge penalty λ to feature diagonal entries (leave intercept unpenalized,
        // with only a microscopic guard against zero-weight degenerate systems).
        for i in 0..AUG_DIM {
            for j in 0..i {
                xtx[i][j] = xtx[j][i];
            }
            if i < RIDGE_DIM {
                xtx[i][i] += eff_lambda;
            } else {
                xtx[i][i] += 1e-9;
            }
        }

        let weights = solve_linear_system(&xtx, &xty)?;
        if weights.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let mut w_sq_err = 0.0f64;
        for (x_raw, y, w) in samples {
            if !y.is_finite() || !w.is_finite() || *w <= 0.0 || x_raw.iter().any(|v| !v.is_finite())
            {
                continue;
            }
            let mut pred = weights[RIDGE_DIM];
            for i in 0..RIDGE_DIM {
                pred += weights[i] * x_raw[i];
            }
            let err = pred - *y;
            w_sq_err += *w * err * err;
        }
        let in_sample_rmse = (w_sq_err / weight_sum).sqrt();

        Some(Self {
            weights,
            lambda: eff_lambda,
            in_sample_rmse,
            sample_count: valid_count,
        })
    }

    /// Fits a robust weighted Ridge model using 3 iterations of Huber IRLS to resist
    /// catastrophic throughput outliers (e.g. sudden background throttling or swap spikes).
    pub fn fit_robust(
        samples: &[([f64; RIDGE_DIM], f64, f64)],
        lambda: f64,
        iterations: usize,
    ) -> Option<Self> {
        let mut model = Self::fit(samples, lambda)?;
        let iters = iterations.clamp(1, 5);
        let mut reweighted = samples.to_vec();

        for _ in 0..iters {
            let mut abs_res: Vec<f64> = Vec::with_capacity(reweighted.len());
            for (x, y, w) in samples {
                if !y.is_finite() || !w.is_finite() || *w <= 0.0 || x.iter().any(|v| !v.is_finite())
                {
                    continue;
                }
                let pred = model.predict(x);
                if pred.is_finite() {
                    abs_res.push((y - pred).abs());
                }
            }
            if abs_res.len() < MIN_RIDGE_SAMPLES {
                break;
            }
            abs_res.sort_by(|a, b| a.total_cmp(b));
            let mid = abs_res.len() / 2;
            let mad = if abs_res.len() % 2 == 1 {
                abs_res[mid]
            } else {
                (abs_res[mid - 1] + abs_res[mid]) / 2.0
            };
            let sigma = (1.4826 * mad).max(0.10);
            let delta = 1.345 * sigma;

            for (dst, (x, y, base_w)) in reweighted.iter_mut().zip(samples.iter()) {
                let pred = model.predict(x);
                let r = if pred.is_finite() {
                    (y - pred).abs()
                } else {
                    delta
                };
                let huber_w = if r <= delta { 1.0 } else { delta / r.max(1e-9) };
                dst.2 = (*base_w * huber_w).max(0.0);
            }

            if let Some(next) = Self::fit(&reweighted, lambda) {
                model = next;
            } else {
                break;
            }
        }
        Some(model)
    }

    /// Evaluates the linear model on a feature vector.
    pub fn predict(&self, x: &[f64; RIDGE_DIM]) -> f64 {
        let mut sum = self.weights[RIDGE_DIM];
        for i in 0..RIDGE_DIM {
            sum += self.weights[i] * x[i];
        }
        sum
    }
}

/// Solves `A x = b` (`AUG_DIM × AUG_DIM`) via Gaussian elimination with partial pivoting.
pub fn solve_linear_system(
    a_in: &[[f64; AUG_DIM]; AUG_DIM],
    b_in: &[f64; AUG_DIM],
) -> Option<[f64; AUG_DIM]> {
    let mut a = *a_in;
    let mut b = *b_in;

    for col in 0..AUG_DIM {
        // Partial pivoting: pick largest absolute value in current column at or below diagonal.
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..AUG_DIM {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for j in (col + 1)..AUG_DIM {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }

    // Back substitution.
    let mut x = [0.0f64; AUG_DIM];
    for i in (0..AUG_DIM).rev() {
        let mut sum = b[i];
        for j in (i + 1)..AUG_DIM {
            sum -= a[i][j] * x[j];
        }
        let diag = a[i][i];
        if !diag.is_finite() || diag.abs() < 1e-12 {
            return None;
        }
        x[i] = sum / diag;
    }

    Some(x)
}
