"""Offline checks for evidence, PRIIPs working calculations and independent pricing."""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import polystat as ps
from polystat.audit.priips.contract import Carry
from polystat.audit.priips.regulatory import risk_class, costs
from polystat.audit.priips.models import _fourier, _Surface, _rates, MODELS

CASE = Path(__file__).resolve().parents[1]/"examples"/"priips_autocall"


def params(name):
    """Read the fixed, synthetic fixtures."""
    return json.loads((CASE/name).read_text(encoding="utf-8"))


class EvidenceTests(unittest.TestCase):
    def test_extract_and_hide_sensitive_data(self):
        src = {"review.py":"password = 'confidential'\nmodel.fit(X_test, y) # confidential\n"}
        review = ps.inspect_sources(src)
        self.assertNotIn("confidential",review.findings.to_string())
        self.assertIn("model.fit(X_test, y)",review.findings.excerpt.iloc[1])
        self.assertEqual(review.findings.line.iloc[1],2)
        self.assertEqual(review.findings.sha256.iloc[1],hashlib.sha256(src["review.py"].encode()).hexdigest())

    def test_notebook_and_all_recommendations(self):
        source = {"test.ipynb":json.dumps({"cells":[{"cell_type":"markdown"},
            {"cell_type":"code","source":"y=x.shift(-1)","execution_count":1,"outputs":[]}],
            "metadata":{"polystat_audit":{"design":{"method":"test"}}}})}
        r = ps.ModelAudit(parameter="pd",observed="y",predicted="p").run(sources=source)
        self.assertEqual(r.proofs("code").iloc[0].cell,2)
        self.assertEqual(r.proofs("design").iloc[0].locator,"metadata.polystat_audit.design")
        self.assertTrue(r.tables["Actions"].proof_refs.str.len().gt(0).all())
        for control in r.findings().id:
            self.assertFalse(r.proofs(control).empty)


class ContractTests(unittest.TestCase):
    def test_early_redemption_and_equality(self):
        note = ps.Autocall.parse(params("contract.json"))
        cash,first,loss = note.redeem([[1,.5,.5,.5],[.8,1,1,1],[.8,.7,.5,.7],
                                     [.8,.7,.7,.6],[.9,.8,.7,1.]])
        np.testing.assert_allclose(cash,[10200,10400,10000,6000,10800])
        np.testing.assert_array_equal(first,[0,1,3,3,3])
        np.testing.assert_array_equal(loss,[False,False,False,True,False])
        bad = params("contract.json")
        bad["observations"][-1]["date"] = "2026-01-01"
        with self.assertRaises(ValueError):
            ps.Autocall.parse(bad)

    def test_screening_is_explicit(self):
        base = params("contract.json")["classification"]
        self.assertEqual(ps.classify_priip(base)[0],3)
        for key,want in [("standalone_derivative",1),("unobservable_factors",4),
                         ("linear_or_constant_leverage",2),("loss_above_investment",1)]:
            self.assertEqual(ps.classify_priip({**base,key:True})[0],want)
        with self.assertRaises(ValueError):
            ps.classify_priip({})

    def test_risk_boundaries_and_charges(self):
        p = params("policy.json")
        for j,limit in enumerate(p["vev_bounds"]):
            self.assertEqual(risk_class(limit,p["vev_bounds"],2,p["sri_matrix"]),(j+2,j+2))
        with self.assertRaises(ValueError):
            risk_class(.08,p["vev_bounds"],0,p["sri_matrix"])
        t = params("contract.json")
        costs_at_par = costs(t,10200.)
        self.assertEqual(costs_at_par["entry_cost"],280)
        self.assertAlmostEqual(costs_at_par["riy"],10200/9720-1.02)

    def test_fourier_bs_limit_and_jump_compensator(self):
        t = np.array([.5,1.,1.])
        k = np.array([-.10,0.,.20])
        p = [1.,.04,.0001,0.,.04]
        actual = _fourier(k,t,p)
        np.testing.assert_allclose(actual,ps.black_scholes(1.,np.exp(k),t,0.,.2),atol=2e-6)
        np.testing.assert_allclose(actual,_fourier(k,t,p+[0.,-.1,.20]),atol=1e-10)

    def test_flat_dupire_and_calibration(self):
        t,k = np.repeat([.25,.5,1.],5),np.tile(np.linspace(-.2,.2,5),3)
        local = _Surface(t,k,np.full(len(k),.20))
        np.testing.assert_allclose(local.local(.4,k),.20,atol=1e-10)
        with self.assertRaises(ValueError):
            _Surface(t,k,np.where(t==1.,.01,.2))
        note = ps.Autocall.parse(params("contract.json"))
        carry = Carry(pd.read_csv(CASE/"curves.csv"),note.as_of)
        a,s,error = _rates(pd.read_csv(CASE/"bonds.csv"),carry,note,0.)
        np.testing.assert_allclose([a,s],[.18,.012],atol=1e-6)
        self.assertLess(error,.0001)


class DossierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)/"local"
        shutil.copytree(CASE,self.folder)
        self.audit = ps.PRIIPSAudit(models=(),seed=102)

    def test_synthetic_recalculation_offline_and_repeatable(self):
        with patch("socket.socket.connect",side_effect=AssertionError("network")):
            r = self.audit.run(self.folder)
            other = self.audit.run(self.folder)
        pd.testing.assert_frame_equal(r.comparison,other.comparison)
        d = r.comparison.set_index("metric")
        self.assertEqual(d.loc["stress","rounded"],4666.33)
        self.assertEqual(d.loc["moderate","status"],"rapproché")
        self.assertEqual(d.loc["total_cost","gap"],20)
        self.assertIn("history_start",d.loc["favourable","reason"])
        self.assertEqual(d.loc["mrm","recalculated"],5)
        self.assertEqual(d.loc["sri","recalculated"],5)
        self.assertIn("assert",r.controls.excerpt.iloc[0])
        self.assertEqual(len(r.tables["Scénarios"]),4)
        self.assertTrue(r.findings.proof_refs.str.len().gt(0).all())
        altered = ps.PRIIPSAudit(models=(),tolerances={"total_cost":20.}).run(self.folder)
        self.assertEqual(altered.comparison.set_index("metric").loc["total_cost","status"],"rapproché")
        self.assertNotEqual(altered.tables["Exécution"].value.iloc[-1],r.tables["Exécution"].value.iloc[-1])

    def test_no_history_never_replaced_by_mc(self):
        (self.folder/"history.csv").rename(self.folder/"not_supplied.csv")
        result = ps.PRIIPSAudit(models=["Black-Scholes"],mc_paths=1000,steps=8).run(self.folder)
        self.assertEqual(result.models.status.item(),"calculé")
        t = result.comparison.set_index("metric")
        self.assertEqual(t.loc["moderate","status"],"indisponible")
        self.assertTrue(pd.isna(t.loc["mrm","recalculated"]))

    def test_no_rates_or_wrong_market_date(self):
        (self.folder/"bonds.csv").rename(self.folder/"unused.csv")
        result = ps.PRIIPSAudit(models=["Hull-White"]).run(self.folder)
        self.assertEqual(result.models.status.item(),"indisponible")
        q = pd.read_csv(self.folder/"options.csv")
        q.loc[0,"as_of"] = "2024-12-30"
        q.to_csv(self.folder/"options.csv",index=False)
        r = ps.PRIIPSAudit(models=["Black-Scholes"]).run(self.folder)
        self.assertIn("hors date",r.models.detail.item())

    def test_no_credit_input(self):
        t = params("contract.json")
        t.pop("crm")
        (self.folder/"contract.json").write_text(json.dumps(t),encoding="utf-8")
        d = self.audit.run(self.folder).comparison.set_index("metric")
        self.assertEqual(d.loc["sri","status"],"indisponible")
        self.assertTrue(np.isfinite(d.loc["mrm","recalculated"]))

    def test_automatic_control_location_and_dated_execution(self):
        code = b"assert category == 3  # DIC:C01\n"
        (self.folder/"test.py").write_bytes(code)
        c = pd.read_csv(self.folder/"controls.csv").iloc[:1].copy()
        c["evidence"] = "test.py"
        c.drop(columns=["line"]).to_csv(self.folder/"controls.csv",index=False)
        log = pd.DataFrame([dict(id="C01",as_of="2024-12-31",sha256=hashlib.sha256(code).hexdigest(),
                                 result="pass")])
        log.to_csv(self.folder/"executions.csv",index=False)
        control = self.audit.run(self.folder).controls.iloc[0]
        self.assertEqual(control.conclusion,"satisfaisant")
        self.assertEqual(control.line,1)
        (self.folder/"test.py").write_bytes(code+b"# changed\n")
        self.assertEqual(self.audit.run(self.folder).controls.conclusion.item(),"à améliorer")

    def test_missing_dossier_and_bad_configuration(self):
        d = self.folder/"empty"
        d.mkdir()
        r = self.audit.run(d)
        self.assertTrue(r.comparison.status.eq("indisponible").all())
        self.assertTrue(len(r.report().pages))
        with self.assertRaises(ValueError):
            ps.PRIIPSAudit(paths=9999)
        with self.assertRaises(ValueError):
            ps.PRIIPSAudit(tolerances={"not_a_metric":1})
        with self.assertRaises(ValueError):
            self.audit.run("https://invalid.example")

    def test_joint_model_comparison(self):
        result = ps.PRIIPSAudit(mc_paths=1600,steps=12).run(self.folder)
        self.assertEqual(list(result.models.model),list(MODELS))
        self.assertTrue(result.models.status.eq("calculé").all(),result.models.detail.to_list())
        self.assertTrue((result.models.ci_high>=result.models.fair_value).all())
        self.assertTrue(result.models.early_probability.between(0,1).all())
        self.assertTrue(result.models.loss_barrier_probability.between(0,1).all())
        np.testing.assert_allclose(result.tables["Rappels"].groupby("model").probability.sum(),1.)
        self.assertGreater(result.tables["Dispersion"].spread.item(),0.)
        self.assertFalse(result.models.loc[result.models.model=="Heston","feller"].item())
        self.assertEqual(len(result.tables["Revalorisation"]),len(MODELS)*28)
        self.assertTrue(result.export(self.folder/"audit.html").is_file())
