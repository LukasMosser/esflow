"""Small CPU twin experiment. Run with Python 3.12 from the Rumbal checkout.

Build the locked native driver first with
cargo build --release --locked --manifest-path native/Cargo.toml --target-dir target
Then run python3.12 /path/to/pilot.py 23 24 25 > pilot.json
Reference run used Rumbal 3974ca3 with its vendored Darcy 90038fff, Rust 1.92.0.

The original shared_manifold model supplies synthetic measurements. Days 1-3 are
the history. Shut P1 during days 4-6 while the separator rises from 3 to 5 MPa.
Both producers return on day 7. The reference and forecasts have identical physics.
Only the two completion factors and the effective trunk diameter are uncertain.
The update follows Emerick and Reynolds (2013), doi:10.1016/j.cageo.2012.03.011.
The reported intervals cover ensemble predictions conditional on the schedule.
All seeds use the same noisy data. They assess Monte Carlo variation only.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import exp, fsum, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path("bench/native/cases/shared_manifold")
EXE = Path("target/release/rumbal-darcy")
N = 128
ALPHAS = [4.0] * 4
# Independent log-normal multipliers for P1, P2 and the shared trunk.
MEDIANS = [0.90, 1.15, 1.03]
LOG_SD = [0.25, 0.25, 0.05]
# Independent field meter, separate P1 test meter, and manifold pressure sensor.
SIGMA = [1.5, 1.5, 1.5, 1.25, 0.04]
MEASUREMENTS = ["field_oil_d1", "field_oil_d2", "field_oil_d3", "p1_oil_d3", "manifold_mpa_d3"]
TARGETS = ["field_oil_d4", "trunk_drop_mpa_d7"]
DAY = 86400
OBS_SEED = 27


def solve_spd(matrix, rhs):
    n = len(rhs)
    l = [[0.0] * n for _ in rhs]
    for i in range(n):
        for j in range(i + 1):
            v = matrix[i][j] - fsum(l[i][k] * l[j][k] for k in range(j))
            l[i][j] = sqrt(v) if i == j else v / l[j][j]
    x = list(rhs)
    for i in range(n):
        x[i] = (x[i] - fsum(l[i][j] * x[j] for j in range(i))) / l[i][i]
    for i in reversed(range(n)):
        x[i] = (x[i] - fsum(l[j][i] * x[j] for j in range(i+1,n))) / l[i][i]
    return x


def update(models, forecasts, data, sigma, alpha, noise):
    # All arrays have members as rows. A dense observation solve is enough here.
    m = len(data)
    cols = list(zip(*[x + y[:m] for x,y in zip(models,forecasts,strict=True)]))
    centers = list(map(mean,cols))
    anomalies = [[u - mu for u in col] for col, mu in zip(cols,centers)]
    def cov(a,b):
        return fsum(u*v for u,v in zip(a,b)) / (len(models)-1)
    y = anomalies[-m:]
    c = [[cov(a,b) + (alpha*sigma[i]**2 if i==j else 0.0)
          for j,b in enumerate(y)] for i,a in enumerate(y)]
    gain = [solve_spd(c,[cov(a,b) for b in y]) for a in anomalies[:-m]]
    new = []
    for x, pred, z in zip(models, forecasts, noise, strict=True):
        delta = [data[i]+sqrt(alpha)*sigma[i]*z[i]-pred[i] for i in range(m)]
        new.append([u+fsum(k*d for k,d in zip(row,delta)) for u,row in zip(x,gain)])
    return new


def check():
    assert abs(fsum(1/a for a in ALPHAS) - 1) < 1e-12
    assert all(abs(a-b)<1e-12 for a,b in zip(solve_spd([[4,1],[1,3]],[6,7]),[1,2]))
    # A scalar linear Gaussian posterior with prior N(0,1), observation 2, R = 1.
    r = Random(56)
    x = [[r.gauss(0,1)] for _ in range(16000)]
    for a in ALPHAS:
        x = update(x,x,[2.],[1.],a,[[r.gauss(0,1)] for _ in x])
    mu = mean(t[0] for t in x)
    var = fsum((t[0]-mu)**2 for t in x)/(len(x)-1)
    assert abs(mu-1) < 0.03 and abs(var-.5) < 0.03
    return dict(mean=mu, variance=var)


def forward(job):
    work, i, params, future = job
    c1,c2,diam = map(exp, params)
    deck = BASE.with_suffix(".DATA").read_text()
    for orig, value in [("0.48",0.48*c1),("0.36",0.36*c2)]:
        old = "OPEN * " + orig + " 0.5 /"
        assert deck.count(old) == 1
        deck = deck.replace(old,f"OPEN * {value:.17g} 0.5 /")
    path = Path(work)/f"sample-{i}.DATA"
    path.write_text(deck)
    case = json.loads(BASE.with_suffix(".json").read_text())
    trunk, = [ln for ln in case["network"]["links"] if (ln["from"],ln["to"])==("M","S")]
    trunk["pipe"]["diameter_m"] *= diam
    if future:
        case["schedule"][1]["shut_wells"] = ["P1"]
    else:
        case["schedule"] = case["schedule"][:1]
    run = subprocess.run([EXE,"run","-",path,"--backend","cpu"],text=True,
                         input=json.dumps(case,allow_nan=False),capture_output=True)
    if run.returncode:
        raise RuntimeError((i,params,run.stderr))
    report = json.loads(run.stdout)
    s = report["states"]
    assert report["backend"] == "cpu"
    assert [a["time_s"] for a in s] == [DAY*d for d in range(1,9 if future else 4)]
    y = [a["production_sm3_s"]["oil"]*DAY for a in s[:3]]
    y += [s[2]["wells"]["P1"]["rate_sm3_s"]["oil"]*DAY,
          s[2]["gathering"]["pressures_pa"]["M"]/1e6]
    if future:
        assert s[3]["modes"]["P1"] == "shut" and s[6]["modes"]["P1"] == "flowing"
        p = s[6]["gathering"]["pressures_pa"]
        y += [s[3]["production_sm3_s"]["oil"]*DAY,(p["M"]-p["S"])/1e6]
    return y


def quantiles(column):
    v = sorted(column)
    def q(p):
        k = p*(len(v)-1)
        lo = int(k)
        return v[lo]+(k-lo)*(v[lo+1]-v[lo])
    return [q(.1),q(.5),q(.9)]


def run(seed):
    rng = Random(seed)
    prior = [[rng.gauss(log(m),s) for m,s in zip(MEDIANS,LOG_SD)] for _ in range(N)]
    errors = [[[rng.gauss(0,1) for _ in SIGMA] for i in prior] for a in ALPHAS]
    output = {"seed":seed}
    with TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=4) as pool:
        def batch(x, future):
            return list(pool.map(forward,[(work,i,z,future) for i,z in enumerate(x)]))
        truth = forward((work,"truth",[0.,0.,0.],True))
        obs = Random(OBS_SEED)
        data = [y + obs.gauss(0,s) for y,s in zip(truth,SIGMA)]
        output["truth"] = dict(zip(MEASUREMENTS+TARGETS,truth))
        output["data"] = dict(zip(MEASUREMENTS,data))
        y0 = batch(prior,True)
        def summarize(y):
            return {k:quantiles(v) for k,v in zip(MEASUREMENTS+TARGETS,zip(*y))}
        output["prior"] = summarize(y0)
        for name,m in [("field",3), ("field_p1",4), ("field_p1_pressure",5)]:
            x,y = prior,y0
            for step,a in enumerate(ALPHAS):
                # No future measurements enter this update.
                x = update(x,[v[:m] for v in y],data[:m],SIGMA[:m],a,errors[step])
                y = batch(x,step+1==len(ALPHAS))
            output[name] = summarize(y)
    return output


if __name__ == "__main__":
    result = dict(linear_check=check(),n=N,alphas=ALPHAS,obs_seed=OBS_SEED,
                  median_multipliers=MEDIANS,log_sd=LOG_SD,sigma=SIGMA,
                  rates="standard m3/day", pressure="MPa", quantiles=[0.1,0.5,0.9],
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (EXE,BASE.with_suffix(".DATA"),BASE.with_suffix(".json"))},
                  runs=[run(int(s)) for s in (sys.argv[1:] or [23])])
    print(json.dumps(result,indent=2,allow_nan=False))

