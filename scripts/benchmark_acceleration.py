"""Benchmark installed engines locally on the same synthetic inputs and random stream."""
import argparse
import json
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np
import polystat as ps
from polystat.acceleration import kernels


def cases(n):
    """Prepare a fixed mixture of rank, dense, resampling, diffusion and time-series workloads."""
    rng = np.random.default_rng(102)
    time = rng.integers(1, max(n//4,5)+1,n).astype(float)
    event = rng.random(n)<.65
    weight = rng.uniform(.1,2.0,n)
    risk = np.round(-time/time.max()+rng.normal(size=n),3)
    pairs = ps.ComparablePairs(np.column_stack([time,event]))
    x = rng.normal(size=(min(n,4096),64))
    ix = rng.integers(n,size=(100,min(n,2000)))
    rows = rng.normal(size=ix.shape)
    ends = np.arange(1,rows.shape[1],5)
    sd = np.sqrt(ends*(rows.shape[1]-ends)/rows.shape[1])
    return {
        "C-index": lambda: pairs.score(risk,weight),
        "Somers D": lambda: ps.somers_d(time,risk,weights=weight),
        "Gram matrix": lambda: ps.matmul(x.T,x),
        "GBM paths": lambda: ps.simulate_black_scholes(100.,1.,.04,.2,4096,64,seed=102),
        "Bootstrap sums": lambda: kernels.gather(weight,ix),
        "Split contrasts": lambda: kernels.contrast(rows,ends,sd),
        "Log returns": lambda: kernels.step(.01,weight,risk,0.,.05),
        "EWMA": lambda: kernels.ewma(weight,.94),
    }


def run(n, repeats, requested):
    """Report first invocation and warm medians separately, with validation outside the timer."""
    available = ps.available_engines(probe_cuda="cuda" in requested)
    engines = list(dict.fromkeys(["python",*requested]))
    missing = [key for key in engines if not available.get(key,{}).get("available")]
    if missing:
        raise RuntimeError(f"Requested engines unavailable: {missing}. Run ps.available_engines().")
    report = dict(platform=platform.platform(),python=sys.version,polystat=ps.__version__,
                  numpy=np.__version__,size=n,repeats=repeats,seed=102,engines=available,results=[])
    for operation, call in cases(n).items():
        candidates = [e for e in engines if e != "blas" or operation == "Gram matrix"]
        timings = {e:[] for e in candidates}
        first = {}
        for engine in candidates:
            with ps.use_engine(engine, n_jobs=1, audit_trail=False, validate_results=False):
                start = perf_counter()
                result = call()
                first[engine] = 1000*(perf_counter()-start)
                if engine == "python":
                    expected = result
                np.testing.assert_allclose(result,expected,rtol=1e-10,atol=1e-12,equal_nan=True)
        # Rotate the starting engine to reduce sensitivity to system load and CPU frequency.
        for trial in range(repeats):
            offset = trial % len(candidates)
            for engine in candidates[offset:]+candidates[:offset]:
                with ps.use_engine(engine, n_jobs=1, audit_trail=False, validate_results=False):
                    start = perf_counter()
                    call()
                    timings[engine].append(1000*(perf_counter()-start))
        baseline = median(timings["python"])
        for engine in candidates:
            warm = median(timings[engine])
            with ps.use_engine(engine, n_jobs=1, audit_trail=True, validate_results=False):
                call()
                log = ps.acceleration_log(clear=True)
                report["results"].append(dict(operation=operation,requested=engine,
                    actual=log[-1]["engine"],first_ms=first[engine],median_ms=warm,speedup=baseline/warm))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,default=20000)
    parser.add_argument("--repeats",type=int,default=9)
    parser.add_argument("--engines",nargs="+",default=["auto","blas"])
    parser.add_argument("--json",help="Optional local report path")
    args = parser.parse_args()
    if args.size < 10 or args.repeats < 1:
        parser.error("Use --size >= 10 and --repeats >= 1.")
    result = run(args.size,args.repeats,args.engines)
    print("Workload           Requested   Actual       First ms   Median ms    Speedup")
    for row in result["results"]:
        print("{operation:18} {requested:11} {actual:11} {first_ms:9.3f} {median_ms:11.3f} "
              "{speedup:9.2f}x".format(**row))
    if args.json:
        with open(args.json,"w",encoding="utf-8") as file:
            json.dump(result,file,indent=2)
