use crate::{Matrix, Result, check};

/// Independent standard deviations or a symmetric positive definite covariance.
#[derive(Clone, Copy)]
pub enum Errors<'a> {
    Sigma(&'a [f64]),
    Covariance(&'a [Vec<f64>]),
}

pub fn validate_schedule(alphas: &[f64]) -> Result<()> {
    let total: f64 = alphas.iter().map(|x| x.recip()).sum();
    if alphas.iter().any(|x| !x.is_finite() || *x < 1.) || (total - 1.).abs() > 1e-10 {
        return Err("inflations must be finite, >= 1 and sum(1/alpha) must be 1".into());
    }
    Ok(())
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn cholesky(mut a: Matrix) -> Result<Matrix> {
    for i in 0..a.len() {
        for j in 0..=i {
            let v = a[i][j] - dot(&a[i][..j], &a[j][..j]);
            if !v.is_finite() || (i == j && v <= 0.) {
                return Err(format!(
                    "non-positive or nonfinite Cholesky pivot at {i},{j}"
                ));
            }
            a[i][j] = if i == j { v.sqrt() } else { v / a[j][j] };
        }
    }
    Ok(a)
}
fn lower(l: &[Vec<f64>], x: &mut [f64]) {
    for i in 0..x.len() {
        x[i] = (x[i] - dot(&l[i][..i], &x[..i])) / l[i][i];
    }
}
fn solve(l: &[Vec<f64>], x: &mut [f64]) {
    lower(l, x);
    for i in (0..x.len()).rev() {
        x[i] /= l[i][i];
        let z = x[i];
        for (v, a) in x[..i].iter_mut().zip(&l[i]) {
            *v -= z * a;
        }
    }
}

pub(crate) struct Whitening<'a> {
    sigma: &'a [f64],
    factor: Matrix,
}
impl Whitening<'_> {
    fn apply(&self, row: &mut [f64]) {
        if self.factor.is_empty() {
            for (a, s) in row.iter_mut().zip(self.sigma) {
                *a /= s;
            }
        } else {
            lower(&self.factor, row);
        }
    }
}

pub(crate) fn validate<'a>(
    x: &[Vec<f64>],
    d: &[f64],
    e: Errors<'a>,
    loc: Option<&[Vec<f64>]>,
) -> Result<Whitening<'a>> {
    if x.len() < 2 || d.is_empty() || d.iter().any(|v| !v.is_finite()) {
        return Err("need >=2 members and nonempty finite observations".into());
    }
    let (p, m) = (x[0].len(), d.len());
    check(x, x.len(), p, "models")?;
    if let Some(l) = loc {
        check(l, p, m, "localization")?;
        if l.iter().flatten().any(|w| !(0.0..=1.).contains(w)) {
            return Err("localization weights must be in [0,1]".into());
        }
    }
    whiten(m, e)
}

/// Validate measurement uncertainties before launching an expensive forward solve.
pub fn validate_errors(m: usize, e: Errors<'_>) -> Result<()> {
    if m == 0 {
        return Err("need observations".into());
    }
    whiten(m, e).map(|_| ())
}

fn whiten(m: usize, e: Errors<'_>) -> Result<Whitening<'_>> {
    match e {
        Errors::Sigma(sigma) => {
            if sigma.len() != m || sigma.iter().any(|x| !x.is_finite() || *x <= 0.) {
                return Err("need one finite positive standard deviation per observation".into());
            }
            Ok(Whitening {
                sigma,
                factor: vec![],
            })
        }
        Errors::Covariance(c) => {
            check(c, m, m, "covariance")?;
            for (i, row) in c.iter().enumerate() {
                for j in 0..i {
                    if (row[j] - c[j][i]).abs() > 1e-12 * row[j].abs().max(c[j][i].abs()) {
                        return Err("covariance must be symmetric".into());
                    }
                }
            }
            Ok(Whitening {
                sigma: &[],
                factor: cholesky(c.to_vec())?,
            })
        }
    }
}

fn gram(a: &[Vec<f64>], ridge: f64) -> Result<Matrix> {
    let mut g = vec![vec![0.; a.len()]; a.len()];
    for (i, row) in a.iter().enumerate() {
        for j in 0..=i {
            g[i][j] = dot(row, &a[j]);
        }
        g[i][i] += ridge;
    }
    cholesky(g)
}

fn mean(rows: &[Vec<f64>], j: usize) -> f64 {
    let base = rows[0][j];
    base + rows.iter().map(|r| r[j] - base).sum::<f64>() / rows.len() as f64
}

/// One stochastic ES-MDA update. Supply independent N(0,1) draws, *not* scaled errors.
/// Localization tapers the raw parameter/observation sample cross-covariance.
/// With more observations than members the solve is performed in ensemble space.
pub fn update(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    data: &[f64],
    errors: Errors<'_>,
    alpha: f64,
    z: &[Vec<f64>],
    localization: Option<&[Vec<f64>]>,
) -> Result<Matrix> {
    let whitening = validate(x, data, errors, localization)?;
    let (n, p, m) = (x.len(), x[0].len(), data.len());
    check(y, n, m, "predictions")?;
    check(z, n, m, "standard normal draws")?;
    if !alpha.is_finite() || alpha < 1. {
        return Err("invalid inflation".into());
    }
    let ridge = alpha * (n - 1) as f64;
    let centers: Vec<_> = (0..m).map(|j| mean(y, j)).collect();
    let mut anomalies = y.to_vec();
    let mut innovations = y.to_vec();
    for i in 0..n {
        for j in 0..m {
            anomalies[i][j] -= centers[j];
            innovations[i][j] = data[j] - y[i][j];
        }
        whitening.apply(&mut anomalies[i]);
        whitening.apply(&mut innovations[i]);
        for (v, r) in innovations[i].iter_mut().zip(&z[i]) {
            *v += alpha.sqrt() * r;
        }
    }
    let mut output = x.to_vec();
    // Store one vector of weights per target member. No parameter covariance.
    let dual = m > n;
    let factor = if dual {
        gram(&anomalies, ridge)?
    } else {
        let t: Matrix = (0..m)
            .map(|j| anomalies.iter().map(|a| a[j]).collect())
            .collect();
        gram(&t, ridge)?
    };
    let mut weights = vec![];
    if dual {
        for d in &innovations {
            let mut w: Vec<f64> = anomalies.iter().map(|row| dot(row, d)).collect();
            solve(&factor, &mut w);
            weights.push(w);
        }
        if localization.is_some() {
            // Woodbury residual gives (Y'Y + ridge I)^-1 d without m x m storage.
            for (d, w) in innovations.iter_mut().zip(&weights) {
                for (yi, a) in anomalies.iter().zip(w) {
                    for (v, b) in d.iter_mut().zip(yi) {
                        *v -= a * b;
                    }
                }
                for v in d {
                    *v /= ridge;
                }
            }
        }
    }
    let mut cross = vec![0.; m];
    let mut dx = vec![0.; n];
    for j in 0..p {
        let mu = mean(x, j);
        for (v, member) in dx.iter_mut().zip(x) {
            *v = member[j] - mu;
        }
        if dual && localization.is_none() {
            for (row, w) in output.iter_mut().zip(&weights) {
                row[j] += dot(&dx, w);
            }
            continue;
        }
        cross.fill(0.);
        for (a, yi) in dx.iter().zip(y) {
            for ((v, b), c) in cross.iter_mut().zip(yi).zip(&centers) {
                *v += a * (b - c);
            }
        }
        if let Some(l) = localization {
            for (v, w) in cross.iter_mut().zip(&l[j]) {
                *v *= w;
            }
        }
        whitening.apply(&mut cross);
        if !dual {
            solve(&factor, &mut cross);
        }
        for (row, d) in output.iter_mut().zip(&innovations) {
            row[j] += dot(&cross, d);
        }
    }
    check(&output, n, p, "updated ensemble")?;
    Ok(output)
}
