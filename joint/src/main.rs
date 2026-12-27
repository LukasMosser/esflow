//! Optional two-producer experiment. Only Darcy sees FIELD units.
//! Each pressure trial begins at the same accepted reservoir state.
use darcy::{
    coupling::{Control, Session},
    deck::{read_deck, Deck},
    Options,
};
use rumbal::{
    multiphase::Fluid,
    surface::{match_surface_pressures, SurfaceNetwork},
    tank::Components,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{self, Read},
};

const PSI: f64 = 0.45359237 * 9.80665 / (0.0254 * 0.0254);
const DAY: f64 = 86400.;
const STB: f64 = 0.158987294928;
const MSCF: f64 = 28.316846592;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Interval {
    days: f64,
    network: SurfaceNetwork,
    separator_pa: f64,
    injection_m3_day: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    fluid: Fluid,
    intervals: Vec<Interval>,
}
fn amount(rate: [f64; 3]) -> Components {
    Components {
        oil: rate[0] * STB,
        water: rate[1] * STB,
        gas: rate[2] * MSCF,
    }
}
fn delta(v: Components) -> f64 {
    v.values().into_iter().map(f64::abs).fold(0., f64::max)
}
fn reconcile(
    exported: Components,
    produced: Components,
    initial: Components,
    inventory: Components,
    injected: Components,
) -> Result<f64, String> {
    let residual = inventory - initial + exported - injected;
    for (i, unit) in [STB, STB, MSCF].iter().enumerate() {
        let discrepancy = (exported - produced).values()[i].abs();
        let err = residual.values()[i].abs();
        if !discrepancy.is_finite()
            || !err.is_finite()
            || discrepancy > 1e-10 * produced.values()[i].max(*unit)
            || err > 1e-8 * (initial + injected).values()[i].max(*unit)
        {
            return Err(format!("unbalanced component {i}"));
        }
    }
    Ok(delta(residual))
}
fn simulate(d: &Deck, case: &Input) -> Result<Vec<Value>, String> {
    if case.intervals.is_empty()
        || d.wells.len() != 3
        || ![("P1", false), ("P2", false), ("IW", true)]
            .iter()
            .all(|(name, inj)| {
                d.wells
                    .iter()
                    .any(|w| w.name == *name && w.injector == *inj && (!*inj || w.phase == "WATER"))
            })
    {
        return Err("expected P1, P2 and water injector IW".into());
    }
    let opt = Options {
        blocks: vec![1, 3, 4],
        cnv: 1e-11,
        balance: 1e-11,
        linear_tolerance: 1e-10,
        ..Options::default()
    };
    let mut session = Session::new(d, &opt)?;
    let initial = amount(session.current().inventory);
    let mut exported = Components::default();
    let mut guesses = vec![14e6, 13e6];
    let mut states = Vec::new();
    for (index, p) in case.intervals.iter().enumerate() {
        let limits = [("P1", 0.), ("P2", 0.)];
        let inj = Control::Rate {
            rate: p.injection_m3_day / STB,
            bhp_limit: 4300.,
        };
        let (matched, bhp, trials) = match_surface_pressures(
            &case.fluid,
            &p.network,
            p.separator_pa,
            &limits,
            &guesses,
            |pressures| {
                let trial = session.evaluate(
                    p.days,
                    &[
                        ("P1", Control::Bhp(pressures[0] / PSI)),
                        ("P2", Control::Bhp(pressures[1] / PSI)),
                        ("IW", inj),
                    ],
                )?;
                let feeds = trial
                    .step()
                    .wells
                    .iter()
                    .filter(|w| !w.injector)
                    .map(|w| (w.name.clone(), amount(w.rate) * (1. / DAY)))
                    .collect::<BTreeMap<_, _>>();
                Ok((trial, feeds))
            },
        )
        .map_err(|e| format!("interval {index}: {e}"))?;
        let s = matched.reservoir.step();
        let net = &matched.gathering;
        let ports = &net.separator;
        let lift = Components {
            gas: net.lift_gas_sm3_s,
            ..Components::default()
        };
        let net_rate = (ports.oil_sm3_s + ports.water_sm3_s + ports.gas_sm3_s - lift) * DAY;
        let next = exported + net_rate * p.days;
        let balance = reconcile(
            next,
            amount(s.report.produced),
            initial,
            amount(s.inventory),
            amount(s.report.injected),
        )?;
        let coupling = matched
            .residual
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0., f64::max);
        let transfer = delta(net_rate - amount(s.report.production));
        if coupling > 1e-4
            || net.max_abs_pressure_error_pa > 1e-3
            || transfer > 1e-8
            || s.stats.max_cnv > opt.cnv
            || s.stats.max_balance > opt.balance
        {
            return Err("invalid matched trial".into());
        }
        let wells = &matched.rates;
        let p1 = wells["P1"] * DAY;
        let p2 = wells["P2"] * DAY;
        let pump = net
            .links
            .get("pump")
            .and_then(|l| l.machine.as_ref())
            .ok_or("missing pump")?;
        let choke = net.links.get("flow1").ok_or("missing choke")?;
        let inj_bhp = s
            .wells
            .iter()
            .find(|w| w.name == "IW")
            .ok_or("missing IW")?
            .bhp
            * PSI;
        let blocks: Vec<_> = s.report.blocks.iter().map(|b| b.1 * PSI).collect();
        let row = json!({
           "day":s.report.day,"bhp_pa":bhp,"pressure_pa":net.pressures_pa,"blocks_pa":blocks,
           "field_pressure_pa":s.report.pressure*PSI, "iw_pa":inj_bhp,
           "p1":p1,"p2":p2,"produced_m3_day":net_rate,"injection_m3_day":amount(s.report.injection).water,
           "lift_m3_day":lift.gas*DAY,"separator_gas_m3_day":(ports.gas_sm3_s.gas+ports.oil_sm3_s.gas+ports.water_sm3_s.gas)*DAY,
           "choke_drop_pa":choke.choke_drop_pa,"pump_gain_pa":pump.pressure_gain_pa,
           "power_w":pump.shaft_power_w,"exported_m3":next,"trials":trials,
           "transfer_error_m3_day":transfer,"balance_m3":balance,"match_error_pa":coupling,
           "pipe_error_pa":net.max_abs_pressure_error_pa,"cnv":s.stats.max_cnv,"mb":s.stats.max_balance
        });
        session.accept(matched.reservoir)?;
        guesses = bhp;
        exported = next;
        states.push(row);
    }
    Ok(states)
}
fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("provide FIELD deck")?;
    let d = read_deck(&path)?;
    let mut raw = String::new();
    io::stdin()
        .read_to_string(&mut raw)
        .map_err(|e| e.to_string())?;
    let case: Input = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let result = simulate(&d, &case)?;
    println!(
        "{}",
        serde_json::to_string(&result).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catches_unsubtracted_lift_and_inventory_drift() {
        let zero = Components::default();
        let gas = Components { gas: 50., ..zero };
        assert!(reconcile(zero, zero, gas, gas, zero).is_ok());
        assert!(reconcile(gas, zero, gas, zero, zero).is_err());
        assert!(reconcile(zero, zero, gas, zero, zero).is_err());
    }
}
