//! Empirical risk for a common operating policy over posterior members.
use crate::Result;

#[derive(Debug)]
pub struct Risk {
    pub expected: f64,
    pub lower_cvar: f64,
    pub violation_probability: f64,
}

// Keep a small deciding term when large positive and negative cash flows cancel.
#[derive(Default)]
struct Sum {
    total: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, value: f64) {
        let t = self.total + value;
        self.correction += if self.total.abs() >= value.abs() {
            (self.total - t) + value
        } else {
            (value - t) + self.total
        };
        self.total = t;
    }
    fn value(&self) -> f64 {
        self.total + self.correction
    }
}

/// Probability weighted mean, mean of the worst `tail` mass (splitting atoms),
/// and probability of any constraint violation along a realization.
pub fn risk(npv: &[f64], violated: &[bool], weights: &[f64], tail: f64) -> Result<Risk> {
    if npv.is_empty()
        || npv.len() != violated.len()
        || npv.len() != weights.len()
        || !tail.is_finite()
        || tail <= 0.
        || tail > 1.
        || npv.iter().any(|x| !x.is_finite())
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.)
    {
        return Err("invalid scenario values, weights or lower tail".into());
    }
    let mut total = Sum::default();
    for &w in weights {
        total.add(w);
    }
    let sum = total.value();
    if !sum.is_finite() {
        return Err("weight overflow".into());
    }
    let mut order: Vec<_> = (0..npv.len()).collect();
    order.sort_by(|&i, &j| npv[i].total_cmp(&npv[j]));
    let mut mean = Sum::default();
    let mut downside = Sum::default();
    let mut unfilled = tail;
    let mut failed = Sum::default();
    for i in order {
        let w = weights[i] / sum;
        if violated[i] {
            failed.add(weights[i]);
        }
        mean.add(npv[i] * w);
        let take = w.min(unfilled);
        downside.add(npv[i] * (take / tail));
        unfilled -= take;
    }
    let expected = mean.value();
    let lower_cvar = if tail == 1. {
        expected
    } else {
        downside.value()
    };
    if !expected.is_finite() || !lower_cvar.is_finite() {
        return Err("risk overflow".into());
    }
    Ok(Risk {
        expected,
        lower_cvar,
        violation_probability: (failed.value() / sum).min(1.),
    })
}
