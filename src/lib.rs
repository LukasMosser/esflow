//! Ensemble history matching. Each matrix row is one realization.
//!
//! ```
//! use esflow::{assimilate, Errors};
//! let prior = vec![vec![0.0], vec![1.0], vec![2.0]];
//! let posterior = assimilate(prior, |x| Ok(x.to_vec()), &[1.5],
//!     Errors::Sigma(&[0.2]), &[2., 2.], 42, None)?;
//! assert_eq!(posterior.models, posterior.predictions);
//! # Ok::<(),String>(())
//! ```
#![forbid(unsafe_code)]
mod analysis;
pub mod decision;
pub mod spatial;
pub use analysis::{Errors, update, validate_errors, validate_schedule};

pub type Matrix = Vec<Vec<f64>>;
pub type Result<T> = std::result::Result<T, String>;

fn check(rows: &[Vec<f64>], n: usize, cols: usize, name: &str) -> Result<()> {
    if cols == 0
        || rows.len() != n
        || rows
            .iter()
            .any(|r| r.len() != cols || r.iter().any(|x| !x.is_finite()))
    {
        return Err(format!("{name} must be finite with shape ({n}, {cols})"));
    }
    Ok(())
}

/// Seeded, non-cryptographic normal draws for independent stochastic updates.
pub struct Normals(u64);
impl Normals {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) * 2.0f64.powi(-52)
    }
    pub fn sample(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    pub fn matrix(&mut self, n: usize, m: usize) -> Matrix {
        (0..n)
            .map(|_| (0..m).map(|_| self.sample()).collect())
            .collect()
    }
}

#[derive(Debug)]
pub struct Ensemble {
    pub models: Matrix,
    pub predictions: Matrix,
}

/// Re-evaluate the entire history before each analysis and once after the last.
pub fn assimilate<F>(
    mut models: Matrix,
    mut forward: F,
    data: &[f64],
    errors: Errors<'_>,
    alphas: &[f64],
    seed: u64,
    localization: Option<&[Vec<f64>]>,
) -> Result<Ensemble>
where
    F: FnMut(&[Vec<f64>]) -> Result<Matrix>,
{
    validate_schedule(alphas)?;
    let n = models.len();
    analysis::validate(&models, data, errors, localization)?;
    let mut rng = Normals::new(seed);
    for &alpha in alphas {
        let y = forward(&models)?;
        models = update(
            &models,
            &y,
            data,
            errors,
            alpha,
            &rng.matrix(n, data.len()),
            localization,
        )?;
    }
    let predictions = forward(&models)?;
    check(&predictions, n, data.len(), "posterior predictions")?;
    Ok(Ensemble {
        models,
        predictions,
    })
}
