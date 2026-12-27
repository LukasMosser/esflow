//! Binary stream adapter for the pinned Darcy FIELD solver. One deck per process,
//! each model starts from its own initial state and independently selects steps.
use darcy::{deck::read_deck, Options};
use std::io::{self, Read, Write};
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut deck = read_deck(&args.next().ok_or("missing deck")?)?;
    let count: usize = args
        .next()
        .ok_or("missing batch size")?
        .parse()
        .map_err(|_| "bad size")?;
    let end: usize = args
        .next()
        .ok_or("missing end")?
        .parse()
        .map_err(|_| "bad end")?;
    if !matches!(end, 12 | 120)
        || deck.tstep != vec![30.; 120]
        || deck.permx.len() != 25200
        || deck.wells.len() != 12
        || count == 0
    {
        return Err("invalid Egg schedule or shape".into());
    }
    deck.tstep.truncate(end);
    let mut input = io::stdin().lock();
    let mut raw = vec![0_u8; 25200 * 16];
    for i in 0..count {
        input.read_exact(&mut raw).map_err(|e| e.to_string())?;
        for (j, b) in raw.chunks_exact(8).enumerate() {
            let v = f64::from_le_bytes(b.try_into().unwrap());
            if !(v.is_finite() && v > 0.) {
                return Err("invalid permeability".into());
            }
            if j < 25200 {
                deck.permx[j] = v;
                deck.permy[j] = v;
            } else {
                deck.permz[j - 25200] = v;
            }
        }
        let now = Instant::now();
        let mut rows = vec![];
        let opt = Options::default();
        let emit = |r: darcy::Report| rows.push(r);
        #[cfg(feature = "cuda")]
        let answer = darcy::blackoil::simulate_with(
            &deck,
            &opt,
            darcy::blackoil::Preconditioner::Auto,
            emit,
        );
        #[cfg(not(feature = "cuda"))]
        let answer = darcy::simulate(&deck, &opt, emit);
        let stats = answer.map_err(|e| format!("member {i}: {e}"))?;
        let t = now.elapsed().as_secs_f64();
        darcy::output::diagnostics(&stats, rows.len(), t, t);
        darcy::output::csv(io::stdout().lock(), &rows).map_err(|e| e.to_string())?;
    }
    if input.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
        return Err("trailing data".into());
    }
    io::stdout().flush().map_err(|e| e.to_string())
}
