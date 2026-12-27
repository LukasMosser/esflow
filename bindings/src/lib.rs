use esflow::{Errors, Matrix};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction(signature=(models, predictions, data, alpha, noise, *, sigma=None, covariance=None, localization=None))]
#[allow(clippy::too_many_arguments)]
fn update(
    py: Python<'_>,
    models: Matrix,
    predictions: Matrix,
    data: Vec<f64>,
    alpha: f64,
    noise: Matrix,
    sigma: Option<Vec<f64>>,
    covariance: Option<Matrix>,
    localization: Option<Matrix>,
) -> PyResult<Matrix> {
    let errors = match (&sigma, &covariance) {
        (Some(s), None) => Errors::Sigma(s),
        (None, Some(c)) => Errors::Covariance(c),
        _ => {
            return Err(PyValueError::new_err(
                "provide exactly one of sigma and covariance",
            ));
        }
    };
    py.detach(|| {
        esflow::update(
            &models,
            &predictions,
            &data,
            errors,
            alpha,
            &noise,
            localization.as_deref(),
        )
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn validate_covariance(m: usize, covariance: Matrix) -> PyResult<()> {
    esflow::validate_errors(m, Errors::Covariance(&covariance)).map_err(PyValueError::new_err)
}

#[pyfunction]
fn validate_schedule(alphas: Vec<f64>) -> PyResult<()> {
    esflow::validate_schedule(&alphas).map_err(PyValueError::new_err)
}

#[pyfunction]
fn taper(distance: f64, scale: f64) -> PyResult<f64> {
    esflow::spatial::taper(distance, scale).map_err(PyValueError::new_err)
}

#[pyfunction]
fn gaussian_grid(
    py: Python<'_>,
    shape: [usize; 3],
    ranges: [f64; 3],
    seed: u64,
) -> PyResult<Vec<f64>> {
    py.detach(|| esflow::spatial::gaussian_grid(shape, ranges, seed))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn risk(
    npv: Vec<f64>,
    violated: Vec<bool>,
    weights: Vec<f64>,
    tail: f64,
) -> PyResult<(f64, f64, f64)> {
    let r =
        esflow::decision::risk(&npv, &violated, &weights, tail).map_err(PyValueError::new_err)?;
    Ok((r.expected, r.lower_cvar, r.violation_probability))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(update, m)?)?;
    m.add_function(wrap_pyfunction!(validate_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(validate_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(taper, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_grid, m)?)?;
    m.add_function(wrap_pyfunction!(risk, m)?)?;
    Ok(())
}
