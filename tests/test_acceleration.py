"""Cross-engine numerical parity, validation, lazy boundaries and platform-independent fallbacks."""
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import polystat as ps
from polystat.acceleration import kernels as k
from polystat.acceleration._cuda import _calculate


def engines():
    """Exercise all locally loadable implementations. Missing devices are never emulated as real."""
    detected = ps.available_engines()
    return [key for key, state in detected.items() if state["available"]]


def naive(key, scores, weights, flags=None):
    """Independently enumerate each pair on a small sample to test the optimized rank trees."""
    y = key[:,None]
    allowed = y > y.T
    if flags is not None:
        allowed = flags[:,None] & (allowed | ((y == y.T) & ~flags[None,:]))
    pairs = weights[:,None]*weights[None,:]*allowed
    diff = np.sign(scores[:,None]-scores[None,:])
    credit = diff if flags is None else .5+.5*diff
    return (pairs*credit).sum()/pairs.sum() if pairs.sum() else np.nan


class Policies(unittest.TestCase):
    def setUp(self):
        self.original = ps.get_config()
        ps.configure("python", n_jobs=1, audit_trail=False, validate_results=False)
        ps.acceleration_log(clear=True)

    def tearDown(self):
        ps.configure(**self.original)
        ps.acceleration_log(clear=True)

    def test_scoped_threads_and_validation(self):
        with self.assertRaises(RuntimeError):
            with ps.use_engine("auto", n_jobs=2):
                with ThreadPoolExecutor(1) as pool:
                    self.assertEqual(pool.submit(ps.get_config).result()["engine"], "python")
                self.assertEqual(ps.get_config()["n_jobs"], 2)
                raise RuntimeError()
        self.assertEqual(ps.get_config()["engine"], "python")
        for options in [dict(engine="bad"), dict(n_jobs=0), dict(fast_math=True),
                        dict(precision="float32"), dict(validate_results=1)]:
            with self.assertRaises((ValueError,TypeError)):
                ps.configure(**options)

    def test_lazy_and_log(self):
        self.assertIn("engine", inspect.signature(ps.somers_d).parameters)
        with ps.use_engine("auto", audit_trail=True, validate_results=True):
            plan = ps.matmul([2,4],[3,5],engine="blas",lazy=True)
            plan2 = ps.lazy.simulate_black_scholes(100.,1.,.04,.2,5,4,engine="python")
            self.assertFalse(ps.acceleration_log())
            self.assertEqual(plan.compute(), 26.)
            self.assertEqual(plan2.collect().shape, (5,5))
            log = ps.acceleration_log(clear=True)
            self.assertEqual([x["engine"] for x in log],["blas","python"])
            self.assertEqual(log[-1]["seed"], 102)
            self.assertEqual(log[0]["max_abs_error"], 0.)
            self.assertFalse(ps.acceleration_log())
            json.dumps(log)

    def test_explicit_error_and_auto_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ",{"POLYSTAT_NATIVE_DIR":tmp}):
            plan = ps.lazy.matmul([1.], [2.], engine="c")
            with ps.use_engine("native",audit_trail=True):
                with self.assertRaises(ps.EngineUnavailable):
                    plan.collect()
                with self.assertRaises(ps.EngineUnavailable):
                    ps.matmul([1.],[2.])
                self.assertEqual(ps.acceleration_log()[-1]["status"],"failed")
                self.assertEqual(ps.somers_d(np.arange(2050.),np.arange(2050.),
                                             weights=np.arange(2050.)+1.,engine="auto"),1.)
                self.assertEqual(ps.acceleration_log()[-1]["engine"],"python")
        with patch("polystat.acceleration.runtime._probe",side_effect=ps.EngineUnavailable("gpu")):
            with self.assertRaises(ps.EngineUnavailable):
                ps.matmul([1.],[2.],engine="cuda")

    def test_bad_numerical_result_is_rejected(self):
        with ps.use_engine("blas", validate_results=True, audit_trail=True):
            with patch("scipy.linalg.blas.dgemm",return_value=np.zeros((1,1))):
                with self.assertRaises(AssertionError):
                    ps.matmul([1.], [2.])
            self.assertEqual(ps.acceleration_log()[-1]["status"],"failed")

    def test_semantics_and_bounds(self):
        with ps.use_engine("blas"):
            series = pd.Series([2.,3.],index=["b","a"])
            self.assertEqual(k.product(series,pd.Series([5.,7.],index=["a","b"])),29.)
            self.assertEqual(ps.matmul(np.empty((2,0)),np.empty((0,3))).shape,(2,3))
            with self.assertRaises(ValueError):
                k.gather([1.],[[1]])
            with self.assertRaises(ValueError):
                k.contrast([[1.]], [2], [1.])
            with self.assertRaises(ValueError):
                ps.matmul([1.],[1.,2.])
            with self.assertRaises(ValueError):
                ps.matmul([1j],[2.])

    def test_ranking_ties_censoring_and_weights(self):
        rng = np.random.default_rng(202)
        for n in (1, 2, 10, 31, 136):
            y = rng.integers(1,9,n).astype(float)
            x = rng.integers(-2,4,n).astype(float)
            flags = rng.random(n) > .4
            w = rng.integers(0,4,n).astype(float)
            w[0] = 1.
            target = np.column_stack((y,flags))
            for engine in engines():
                with self.subTest(engine=engine,n=n),ps.use_engine(engine,validate_results=True):
                    expected = naive(-y,x,w,flags)
                    np.testing.assert_allclose(ps.ComparablePairs(target).score(x,w),expected,atol=1e-12)
                    np.testing.assert_allclose(ps.somers_d(y,x,weights=w),naive(y,x,w),atol=1e-12)
                    np.testing.assert_allclose(ps.somers_d(y,x,condition_on="predicted",weights=w),
                                               naive(x,y,w),atol=1e-12)
                    self.assertTrue(np.isnan(ps.somers_d(y*0,x)))

    def test_dense_products_and_threads(self):
        rng = np.random.default_rng(1)
        for name in engines():
            with self.subTest(engine=name), ps.use_engine(name,n_jobs=2,validate_results=True,audit_trail=True):
                for a,b in [(rng.normal(size=(350,120)),rng.normal(size=(120,5))),
                            (np.arange(12.).reshape(4,3).T,np.arange(4.)),
                            (np.arange(6.)[::2],np.ones((3,4))),
                            (np.arange(4.),np.arange(4.))]:
                    a.flags.writeable = False
                    np.testing.assert_allclose(ps.matmul(a,b),a@b,atol=1e-12)
                if name in ("numba","c","cpp","native","rust"):
                    self.assertEqual(ps.acceleration_log()[-4]["workers"],2)

    def test_simulations_filter_bootstrap_and_cuts(self):
        rng = np.random.default_rng(12)
        z = rng.normal(size=240)
        frame = pd.DataFrame(dict(signal=z))
        target = (z+rng.normal(size=len(z))>0).astype(int)
        reference = ps.simulate_black_scholes(80.,1.,.04,.25,160,20,seed=12)
        fixed = ps.Discretizer(method="ctree",permutations=49).fit(frame,target).cutpoints_
        draws = rng.integers(50,size=(256,200))
        w = rng.normal(size=50)
        for name in engines():
            with self.subTest(engine=name), ps.use_engine(name,validate_results=True,n_jobs=2):
                np.testing.assert_allclose(ps.simulate_black_scholes(80.,1.,.04,.25,160,20,seed=12),reference)
                self.assertEqual(ps.Discretizer(method="ctree",permutations=49).fit(
                    frame,target,engine=name,lazy=True).collect().cutpoints_, fixed)
                self.assertTrue(np.isfinite(ps.monte_carlo(80.,85.,1.,.04,.25,product="asian",
                                                            n_paths=300,n_steps=20).price))
                np.testing.assert_allclose(k.gather(w,draws),w[draws].sum(1),atol=1e-12)
                np.testing.assert_allclose(k.ewma(z*z,.94),pd.Series(z*z).ewm(alpha=.06,adjust=False).mean())
                d = np.linspace(.1,.2,34000)
                np.testing.assert_allclose(k.step(.03,d,d,0.,.1),.03-.05*d*d+d*d)
                np.testing.assert_allclose(k.contrast(draws,[1,5,55],[1.,2.,3.]),
                    np.max(np.abs(draws.cumsum(1)[:,[0,4,54]])/[1.,2.,3.],axis=1))

    def test_cluster_interval_matches_explicit_resampling(self):
        y = np.array([4.,1.,5.,4.,5.,3.,1.])
        x = np.arange(7.)
        w = x+1
        groups = [np.arange(2),np.arange(2,5),np.arange(5,7)]
        rng = np.random.default_rng(102)
        draws = []
        for _ in range(100):
            ix = np.concatenate([groups[i] for i in rng.integers(3,size=3)])
            draws.append(naive(y[ix],x[ix],w[ix]))
        for name in engines():
            result = ps.somers_interval(y,x,weights=w,clusters=[2,2,1,1,1,3,3],
                                        n_resamples=100,engine=name)
            np.testing.assert_allclose(result[["lower","upper"]],np.nanquantile(draws,[.025,.975]),atol=1e-12)

    def test_device_algorithm_on_host_arrays(self):
        # This verifies the array algebra even on a host without CUDA. It is not a GPU test.
        rng = np.random.default_rng(8)
        for n in (1, 17, 128, 501):
            y = rng.integers(8,size=n)
            x = rng.integers(50,size=n)
            w = rng.random(n)
            flags = rng.random(n)>.4
            for event in (None,flags):
                order, codes, f, ends, levels, signed = k.rank_plan(y,x,event)
                value = _calculate(np,"rank",(codes,f,w[order],ends,levels,signed))
                np.testing.assert_allclose(value,naive(y,x,w,event),atol=1e-12)
            np.testing.assert_allclose(_calculate(np,"ewma",(w,.98)),k.ewma(w,.98),atol=1e-12)

    def test_pair_sampling_matches_original_order(self):
        rng = np.random.default_rng(102)
        for n in (3,17,100,513):
            y = np.column_stack([rng.integers(1,20,n),rng.integers(0,2,n)])
            y[:2] = [[1,1],[2,0]]
            pairs = ps.ComparablePairs(y)
            full = np.asarray([(i,j) for i in pairs.events for j in pairs.after(i)])
            for cap in (1, 25, len(full)):
                sample = full if cap == len(full) else full[np.sort(
                    np.random.default_rng(102).choice(len(full),min(cap,len(full)),replace=False))]
                np.testing.assert_array_equal(np.column_stack(pairs.pairs(cap)),sample)

    def test_cox_information_matches_explicit_risk_sets(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(240,4))
        t = rng.integers(1,34,240)
        event = rng.random(240) < .7
        model = ps.CoxInference().fit(x,np.column_stack([t,event]))
        score = x@model.coef_
        information = np.zeros((4,4))
        residual = []
        for time in np.unique(t[event]):
            risk, at = t>=time, (t==time)&event
            w = np.exp(score[risk])
            w /= w.sum()
            mean = w@x[risk]
            residual.extend(x[at]-mean)
            z = x[risk]-mean
            information += at.sum()*z.T@(z*w[:,None])
        np.testing.assert_allclose(model.cov_,np.linalg.inv(information),atol=1e-12)
        np.testing.assert_allclose(model.schoenfeld_.iloc[:,:-1],residual,atol=1e-12)
