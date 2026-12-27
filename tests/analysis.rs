use esflow::{
    Errors, Matrix, Normals, assimilate,
    decision::risk,
    spatial::{gaussian_grid, taper},
    update, validate_schedule,
};

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} != {y}");
}

#[test]
fn linear_gaussian_posterior() {
    let n = 20000;
    let prior = Normals::new(98).matrix(n, 1);
    for a in [vec![1.], vec![4.; 4], vec![3., 1.5]] {
        let posterior = assimilate(
            prior.clone(),
            |x| Ok(x.to_vec()),
            &[2.],
            Errors::Sigma(&[1.]),
            &a,
            14,
            None,
        )
        .unwrap();
        let m = posterior.models.iter().map(|v| v[0]).sum::<f64>() / n as f64;
        let var = posterior
            .models
            .iter()
            .map(|v| (v[0] - m).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        close(m, 1., 0.025);
        close(var, 0.5, 0.025);
    }
}

#[test]
fn correlated_errors_and_localization_before_whitening() {
    let models = vec![vec![-1., -1.], vec![0., 0.], vec![1., 1.]];
    let obs = vec![vec![-1., -2.], vec![0., 0.], vec![1., 2.]];
    let cov = vec![vec![4., 2.], vec![2., 2.]];
    let loc = vec![vec![1., 0.], vec![0., 1.]];
    let z = vec![vec![1., -1.]; 3];
    let y = update(
        &models,
        &obs,
        &[0., 0.],
        Errors::Covariance(&cov),
        1.,
        &z,
        Some(&loc),
    )
    .unwrap();
    // Cyy + R = [[5,4],[4,6]], inverse = [[6,-4],[-4,5]] / 14.
    // Lz = [2,0]. Localized Cxy = [[1,0],[0,2]].
    for (row, orig) in y.iter().zip(models) {
        let u = orig[0];
        close(row[0], u + (6. * (2. - u) + 8. * u) / 14., 1e-12);
        close(row[1], u + 2. * (-4. * (2. - u) - 10. * u) / 14., 1e-12);
    }
}

#[test]
fn ensemble_solve_matches_scalar_sufficient_statistic() {
    let x = vec![vec![-1.], vec![0.], vec![1.]];
    let h = [1., -2., 0., 1., 3.];
    let y: Matrix = x
        .iter()
        .map(|r| h.iter().map(|a| a * r[0]).collect())
        .collect();
    let z = vec![vec![0.; 5]; 3];
    let all = vec![vec![1.; 5]];
    let half = vec![vec![0.5; 5]];
    for (l, w) in [
        (None, 1.),
        (Some(all.as_slice()), 1.),
        (Some(half.as_slice()), 0.5),
    ] {
        let result = update(&x, &y, &h, Errors::Sigma(&[1.; 5]), 2., &z, l).unwrap();
        for (before, after) in x.iter().zip(result) {
            close(
                after[0],
                before[0] + w * (1. - before[0]) * 15. / 17.,
                1e-12,
            );
        }
    }
}

#[test]
fn validation_and_failures_are_atomic() {
    for a in [
        vec![],
        vec![0.],
        vec![2.],
        vec![0.5],
        vec![f64::INFINITY],
        vec![f64::NAN],
    ] {
        assert!(validate_schedule(&a).is_err());
    }
    let x = vec![vec![1., 2.], vec![3., 4.]];
    let z = vec![vec![0.; 2]; 2];
    let run = |err: Errors<'_>| update(&x, &x, &[0., 0.], err, 1., &z, None);
    assert!(run(Errors::Sigma(&[0., 1.])).is_err());
    for c in [
        vec![vec![1., 2.], vec![2., 1.]],
        vec![vec![1., 0.], vec![1., 1.]],
        vec![vec![1.]; 2],
    ] {
        assert!(run(Errors::Covariance(&c)).is_err());
    }
    assert!(
        update(
            &x,
            &x,
            &[0., 0.],
            Errors::Sigma(&[1., 1.]),
            1.,
            &z,
            Some(&x)
        )
        .is_err()
    );
    let mut calls = 0;
    let r = assimilate(
        x.clone(),
        |m| {
            calls += 1;
            if calls == 2 {
                Err("solver failed".to_owned())
            } else {
                Ok(m.to_vec())
            }
        },
        &[0., 0.],
        Errors::Sigma(&[1., 1.]),
        &[2., 2.],
        0,
        None,
    );
    assert_eq!(r.unwrap_err(), "solver failed");
    assert_eq!(calls, 2);
    assert_eq!(x[0], [1., 2.]);
}

#[test]
fn gaussian_prior_and_compact_support() {
    close(taper(0., 2.).unwrap(), 1., 0.);
    close(taper(1., 1.).unwrap(), 5. / 24., 1e-14);
    close(taper(2., 1.).unwrap(), 0., 0.);
    assert!(taper(-1., 1.).is_err());
    assert!(gaussian_grid([0, 1, 1], [1.; 3], 0).is_err());
    let grid = gaussian_grid([100, 100, 10], [2., 1., 0.5], 19).unwrap();
    for (stride, len, range) in [(1, 100, 2.), (100, 100, 1.), (10000, 10, 0.5)] {
        let mut c = 0.;
        let mut n = 0;
        for i in stride..grid.len() {
            if !(i / stride).is_multiple_of(len) {
                c += grid[i] * grid[i - stride];
                n += 1;
            }
        }
        close(c / n as f64, (-1.0_f64 / range).exp(), 0.035);
    }
}

#[test]
fn risk_splits_partial_atoms() {
    let r = risk(
        &[30., -10., 10.],
        &[false, true, false],
        &[5., 1., 4.],
        0.25,
    )
    .unwrap();
    close(r.expected, 18., 1e-12);
    close(r.lower_cvar, 2., 1e-12);
    close(r.violation_probability, 0.1, 1e-12);
    assert!(risk(&[0.], &[], &[1.], 1.).is_err());
}

#[test]
fn signed_cash_flow_does_not_lose_the_deciding_term() {
    let r = risk(&[1e18, 1., -1e18], &[false; 3], &[1.; 3], 1.).unwrap();
    close(r.expected, 1. / 3., 1e-15);
    close(r.lower_cvar, r.expected, 0.);
}
