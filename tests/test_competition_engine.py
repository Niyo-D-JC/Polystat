import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

import polystat as ps


class ShiftTests(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(42)
        self.d = pd.DataFrame(dict(signal=gen.normal(size=700), category=gen.choice(list("abc"), 700)))

    def test_population_stability_including_missing_and_new_levels(self):
        for x in [self.d.signal, self.d.category, pd.Series([1., 1., 1.])]:
            self.assertEqual(ps.population_stability_index(x, x), 0.)
        self.assertGreater(ps.population_stability_index([1]*50, [2]*50), 1.)
        self.assertGreater(ps.population_stability_index(["a"]*40, ["x"]*40), 1.)
        a = self.d.copy()
        a.loc[:300, "category"] = np.nan
        drift = ps.covariate_shift(self.d, a).set_index("feature")
        self.assertGreater(drift.loc["category", "psi"], 0.)
        self.assertGreater(drift.loc["category", "target_missing"], .4)

    def test_domain_cross_fitting_and_protection(self):
        x = self.d
        z = x.assign(signal=x.signal+.85, unused=1)
        result = ps.adversarial_validation(x, z, columns=["signal", "category"])
        self.assertGreater(result.auc, .65)
        self.assertTrue(result.used)
        self.assertEqual(len(result.probabilities), 2*len(x))
        self.assertAlmostEqual(result.weights.mean(), 1.)
        self.assertGreater(np.average(x.signal, weights=result.weights), x.signal.mean())
        self.assertGreater(result.effective_n, .5*len(x))
        far = ps.adversarial_validation(x, z.assign(signal=z.signal+40), columns=["signal", "category"])
        self.assertFalse(far.used)
        np.testing.assert_equal(far.weights.to_numpy(), np.ones(len(x)))
        flat = ps.adversarial_validation(x.assign(signal=2), z.assign(signal=2), columns=["signal"])
        self.assertFalse(flat.used)

    def test_labelled_concept_drift(self):
        ref = self.d.assign(p=self.d.signal, expected=self.d.signal+np.sin(self.d.signal))
        changed = ref.assign(expected=ref.expected+1.5)
        signal = ps.concept_drift(ref, changed, observed="expected", predicted="p")
        self.assertTrue((signal.status == "signal").any())
        with self.assertRaises(ValueError):
            ps.concept_drift(ref, changed.assign(expected=np.nan), observed="expected", predicted="p")

    def test_groups_time_domain_and_maturation(self):
        x = pd.DataFrame(dict(date=np.repeat(np.arange(12), 12), group=np.arange(144),
                              region=np.tile(list("abc"), 48)))
        x.loc[141, "group"] = 0
        x["known"] = x.date+1
        folds = ps.validation_folds(x, time_col="date", available_col="known", domain_col="region",
                                    group_col="group", gap=1)
        self.assertEqual(len(folds), 9)
        for f in folds:
            a, b = x.iloc[f.train], x.iloc[f.test]
            self.assertLess(a.known.max(), b.date.min())
            self.assertFalse(set(a.group) & set(b.group))
            self.assertFalse(set(a.region) & set(b.region))
        with self.assertRaises(ValueError):
            ps.validation_folds(x.assign(group="only"), group_col="group", time_col="date")


class CompetitionTests(unittest.TestCase):
    def test_weighted_candidates_predictions_and_permutation(self):
        data = ps.credit_risk_demo(1800)
        features = ["usage", "coverage", "overdue", "segment"]
        test = data[data.year == 2023]
        exp = ps.AutoCompetition("default", features=features, time_col="year",
            models={"base": LogisticRegression(max_iter=500)}, adapt=True, repeats=1)
        exp.fit(data[data.year != 2023], deployment=test[features])
        self.assertEqual(len(exp.leaderboard_), 2)
        self.assertEqual(len(exp.gates_), 3)
        self.assertIn(exp.champion_, exp.decision())
        self.assertEqual(set(exp.scores_.scenario), {"missing", "measurement", "selective_missing",
                                                     "clean", "outage", "population"})
        self.assertFalse(exp.oof_.duplicated(["row", "model"]).any())
        self.assertTrue(np.all((exp.predict(test) >= 0) & (exp.predict(test) <= 1)))
        self.assertGreater(exp.evaluate(test).auc, .6)
        self.assertEqual(len(exp.explain(test, repeats=2)), 4)
        self.assertEqual(exp.compare("base", n_resamples=30).summary.valid.iloc[0], 30)
        with self.assertRaises(ValueError):
            ps.AutoCompetition("default", features=["default"]).fit(data)
        with self.assertRaises(ValueError):
            ps.AutoCompetition("default").fit(data.assign(leak=data.default))

    def test_regression_and_categorical_auto(self):
        rng = np.random.default_rng(9)
        d = pd.DataFrame(dict(x=rng.normal(size=220), record=[str(x) for x in range(220)]))
        d["target"] = 2*d.x+rng.normal(0,.1,220)
        model = ps.AutoCompetition("target", models={"base": Ridge()}, repeats=1).fit(d)
        self.assertEqual(model.features_, ["x"])
        self.assertEqual(model.task_, "regression")
        self.assertGreater(model.evaluate(d).score, -.3)
        multi = d.assign(target=np.where(d.x > .4, "up", np.where(d.x < -.4, "down", "flat")))
        exp = ps.AutoCompetition("target", models={"base": LogisticRegression()}, repeats=1).fit(multi)
        self.assertEqual(exp.task_, "multiclass")
        self.assertEqual(exp.predict(multi).shape, (len(multi), 3))
        self.assertGreater(exp.evaluate(multi).accuracy, .8)

    def test_survival_reuses_censor_aware_estimators(self):
        x, y = ps.survival_demo(140)
        data = x.join(y)
        exp = ps.AutoCompetition(("duration", "event"), models={"cox": ps.WeightedCox()}, repeats=1).fit(data)
        self.assertGreater(exp.evaluate(data).score, .5)
        self.assertEqual(exp.task_, "survival")

    def test_no_missingness_leak(self):
        x = pd.DataFrame(dict(a=np.arange(12), b=np.tile([True, False], 6)))
        for kind in ("missing", "outage", "selective_missing"):
            z, ix = ps.StressScenario("mask", kind, case_mix_column="a", fraction=.8).apply(x, x)
            self.assertFalse(x.isna().any().any())
            self.assertTrue(z.a.isna().any())
            np.testing.assert_array_equal(ix, np.arange(len(x)))
