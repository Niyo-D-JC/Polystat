"""Offline examples of engine discovery, lazy execution, numerical validation and audit evidence."""
import numpy as np
import pandas as pd
import polystat as ps


def main():
    """Compare every detected CPU engine on the same small synthetic loan sample."""
    rng = np.random.default_rng(102)
    n = 4096
    frame = pd.DataFrame(dict(loss=rng.random(n), exposure=rng.uniform(1,100,n)))
    frame["estimate"] = .7*frame.loss+.3*rng.random(n)
    # Alternatively, read your own local file with the same roles.
    # frame = pd.read_csv("losses.csv", usecols=["loss","estimate","exposure"])
    # frame = pd.read_excel("losses.xlsx", sheet_name="LGD")
    # frame = ps.read_starter_data("losses.parquet")
    # frame = frame.rename(columns={"observed":"loss","score":"estimate","balance":"exposure"})
    features = frame[["loss","estimate"]].to_numpy(float)
    expected = ps.somers_d(frame.loss,frame.estimate,weights=frame.exposure,engine="python")
    engines = ps.available_engines(probe_cuda=False)
    print(pd.DataFrame(engines).T)
    # For NVIDIA machines use ps.available_engines(probe_cuda=True) above.
    for name in ("python","auto","c","cpp","rust","numba","blas","cuda"):
        if not engines.get(name,{}).get("available"):
            continue
        with ps.use_engine(name,n_jobs=2,validate_results=True,audit_trail=True):
            rank = ps.somers_d(frame.loss,frame.estimate,weights=frame.exposure,lazy=True)
            gram = ps.lazy.matmul(features.T,features)
            paths = ps.lazy.simulate_black_scholes(100.,1.,.04,.2,n_paths=256,n_steps=24,seed=102)
            d, matrix, sample = ps.collect(rank,gram,paths)
            np.testing.assert_allclose(d,expected,rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(matrix,features.T@features,rtol=1e-10,atol=1e-12)
            print(name, "D =", round(d,6), "mean terminal level =", round(sample[-1].mean(),6))
            log = pd.DataFrame(ps.acceleration_log(clear=True))
            print(log[["kernel","engine","status","seconds","jit_seconds","max_abs_error"]])
            # log.to_csv(f"validation_{name}.csv", index=False)
    # An explicit engine on a deferred task travels with that task.
    # task = ps.lazy.somers_interval(frame.loss,frame.estimate,weights=frame.exposure,
    #                               n_resamples=500,random_state=102,engine="cpp")
    # print(task.collect())
    # To override the context until the next configure call, use ps.configure(engine="auto").
    # To return to the reference, use ps.configure(engine="python").


if __name__ == "__main__":
    main()
