//! Compact localization and separable exponential Gaussian priors on Cartesian cells.
use crate::{Normals, Result};

/// Gaspari–Cohn fifth-order taper. Support ends at twice the scale.
pub fn taper(distance: f64, scale: f64) -> Result<f64> {
    if !distance.is_finite() || distance < 0. || !scale.is_finite() || scale <= 0. {
        return Err("need nonnegative finite distance and positive finite scale".into());
    }
    let r = distance / scale;
    let w = if r <= 1. {
        1. + r * r * (-5. / 3. + r * (5. / 8. + r * (0.5 - r / 4.)))
    } else if r < 2. {
        4. - 5. * r + r * r * (5. / 3. + r * (5. / 8. + r * (-0.5 + r / 12.))) - 2. / (3. * r)
    } else {
        0.
    };
    Ok(w.clamp(0., 1.))
}

/// Unit variance, zero mean, I-fastest. Ranges are e-folding distances in cells.
/// Each axis uses a stationary AR(1) factor. Memory is linear in cell count.
pub fn gaussian_grid(shape: [usize; 3], ranges: [f64; 3], seed: u64) -> Result<Vec<f64>> {
    let n = shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or("grid overflow")?;
    if n == 0 || ranges.iter().any(|r| !r.is_finite() || *r <= 0.) {
        return Err("invalid grid or ranges".into());
    }
    let mut rng = Normals::new(seed);
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| "grid too large")?;
    v.extend((0..n).map(|_| rng.sample()));
    let mut stride = 1;
    for (len, r) in shape.into_iter().zip(ranges) {
        let a = (-1. / r).exp();
        let b = (-(-2. / r).exp_m1()).sqrt();
        for i in stride..n {
            if !(i / stride).is_multiple_of(len) {
                v[i] = a * v[i - stride] + b * v[i];
            }
        }
        stride *= len;
    }
    Ok(v)
}
