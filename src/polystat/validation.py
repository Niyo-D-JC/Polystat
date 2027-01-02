"""Independent, prediction-based validation of external and Polystat models."""
from .acceleration.kernels import product as _product
from .execution import lazy_option
from .acceleration.runtime import accelerated
from .progress import track
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from .common import DEFAULT_RANDOM_STATE
from .credit import credit_metrics, somers_d
from .data import as_frame
from .diagnostics import profile
from .interpretation import interpret_tests, recommend_methods
from .monitoring import population_stability_index, covariate_shift, concept_drift
from .uncertainty import bootstrap_interval, bayesian_rate


@dataclass
class ValidationResult:
    """Store aggregate metrics, detailed validation tables, threshold findings and assumptions for
    one frozen predictor.

    Attributes
    ----------
    metrics : pandas.Series
        Named performance measures and their estimated values.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    issues : pandas.DataFrame
        Technical reservations and controls requiring attention.
    notes : list
        Interpretation notes and limitations to show with the estimates.
    """
    metrics: pd.Series
    tables: dict
    issues: pd.DataFrame
    notes: list = field(default_factory=list)

    def summary(self):
        """Return a copy of the aggregated validation metrics without exposing the stored Series to
        mutation.

        Returns
        -------
        pandas.Series
            Copy of the model metrics on the evaluated population.
        """
        return self.metrics.copy()

    def findings(self):
        """Return all recorded control values, thresholds, statuses and suggested responses.

        Returns
        -------
        pandas.DataFrame
            All checks and their recorded outcomes.
        """
        return self.issues.copy()

    def recommendations(self):
        """Select the controls needing review or further evidence and their corresponding recommended
        actions.

        Returns
        -------
        pandas.DataFrame
            Follow-up actions for controls whose status differs from ok.
        """
        return self.issues.loc[self.issues.status != "ok", ["control", "action"]].copy()

    @lazy_option
    def export(self, path, **kwargs):
        """Build and export a RiskReport in the requested file format using the supplied report
        settings.

        Parameters
        ----------
        path : str or Path
            Local file location, resolved from the working directory when relative.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        str or Path
            Local destination of the exported validation report.
        """
        from .reporting import RiskReport
        return RiskReport.from_validation(self, **kwargs).export(path)


def _binary_diagnostics(y,p,w):
    """Weighted AUC, Gini, two-sided KS and joint recalibration on log odds, without refitting scores.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    p : array-like
        Event probabilities in observation order. Larger values indicate higher risk.
    w : array-like
        Nonnegative observation weights. Larger values give an observation more influence.
    """
    out = dict(auc=np.nan,gini=np.nan,ks=np.nan,calibration_intercept=np.nan,
               calibration_slope=np.nan,brier=np.average((p-y)**2,weights=w))
    use = w>0
    y,p,w = y[use],p[use],w[use]
    if len(np.unique(y))<2:
        return out
    auc = roc_auc_score(y,p,sample_weight=w)
    fp,tp,_ = roc_curve(y,p,sample_weight=w)
    out.update(auc=auc,gini=2*auc-1,ks=np.max(abs(tp-fp)))
    x = logit(np.clip(p,1e-10,1-1e-10))
    if (np.ptp(x)<1e-10 or x[y==0].max()<=x[y==1].min() or
            x[y==1].max()<=x[y==0].min()):
        return out
    m = np.column_stack([np.ones(len(x)),x])
    w = w/w.sum()
    def objective(b):
        """Return weighted negative Bernoulli log likelihood and its gradient.

        Parameters
        ----------
        b : array-like
            Trial calibration intercept and slope.
        """
        z = _product(m, b)
        return _product(w, np.logaddexp(0,z)-y*z), _product(m.T, w*(expit(z)-y))
    fit = minimize(objective,[0.,1.],jac=True,method="BFGS",tol=1e-8)
    if fit.success:
        out.update(calibration_intercept=fit.x[0],calibration_slope=fit.x[1])
    return out


def _performance(y, p, w, binary):
    """Compute weighted credit error and discrimination measures, economic bias and optional binary
    probability metrics.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    p : array-like
        Event probabilities in observation order. Larger values indicate higher risk.
    w : array-like
        Nonnegative observation weights. Larger values give an observation more influence.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    """
    result = credit_metrics(y, p, weights=w)
    result["effective_n"] = w.sum()**2 / (_product(w, w))
    result["economic_bias"] = _product(w, p-y)
    result["unweighted_somers_d"] = somers_d(y, p)
    if binary:
        result.update(events=int(y.sum()),average_precision=np.nan,**_binary_diagnostics(y,p,w))
        if len(np.unique(y[w > 0])) == 2:
            result.update(average_precision=average_precision_score(y, p, sample_weight=w))
    return result


class ModelValidation:
    """Frozen-prediction review. All policy thresholds are explicit and replaceable.

    Parameters
    ----------
    parameter : str
        Use pd or binary for event risk. Use lgd, ccf, ead or regression for numerical responses.
    observed : str
        Realized outcome and frozen estimate field names respectively.
    predicted : str
        Realized outcome and frozen estimate field names respectively.
    exposure : str, optional
        Optional nonnegative exposure weight field.
    period : str, optional
        Observation period used to define reporting cohorts.
    segment : str, optional
        Population segment used for separate estimates and comparisons.
    cluster : str, optional
        Entity key for whole-group bootstrap draws.
    features : sequence of str, default=()
        Names of the variables to use, in design order.
    thresholds : mapping, optional
        Diagnostic limits in the original metric units, keyed by control.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    """
    def __init__(self, *, parameter, observed, predicted, exposure=None, period=None, segment=None,
                 cluster=None, features=(), thresholds=None, confidence=.95,
                 random_state=DEFAULT_RANDOM_STATE):
        """Specify outcome, score, optional exposure and segmentation roles, decision thresholds,
        confidence level and bootstrap seed.

        Parameters
        ----------
        parameter : str
            Use pd or binary for event risk. Use lgd, ccf, ead or regression for numerical
            responses.
        observed : str
            Realized outcome and frozen estimate field names respectively.
        predicted : str
            Realized outcome and frozen estimate field names respectively.
        exposure : str, optional
            Optional nonnegative exposure weight field.
        period : str, optional
            Observation period used to define reporting cohorts.
        segment : str, optional
            Population segment used for separate estimates and comparisons.
        cluster : str, optional
            Entity key for whole-group bootstrap draws.
        features : sequence of str, default=()
            Names of the variables to use, in design order.
        thresholds : mapping, optional
            Diagnostic limits in the original metric units, keyed by control.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.parameter, self.observed, self.predicted = parameter, observed, predicted
        self.exposure, self.period, self.segment, self.cluster = exposure, period, segment, cluster
        self.features, self.confidence = list(features), confidence
        self.thresholds = dict(min_n=30, min_d=0., max_psi=.20, max_missing=.2, max_bias=None,
                               max_economic_bias=None, min_ess_fraction=.5, max_inversions=0)
        if thresholds is not None:
            if set(thresholds)-self.thresholds.keys():
                raise ValueError("Unknown validation threshold.")
            self.thresholds.update(thresholds)
        if (parameter not in ("pd", "lgd", "ead", "ccf", "regression", "binary")
                or not 0 < confidence < 1 or observed == predicted
                or set(self.features).intersection([observed, predicted])
                or any(val is not None and (not np.isfinite(val) or key != "min_d" and val < 0)
                       for key, val in self.thresholds.items())):
            raise ValueError("Invalid parameter, field or threshold.")
        self.random_state = random_state

    @accelerated
    def run(self, data, *, reference=None, scale=None, n_resamples=300, block_size=None):
        """Validate frozen predictions against mature realizations. Optional reference data enable
        stability checks, and scale supplies independently fitted classes. Return a
        ValidationResult with paired resampling uncertainty when n_resamples is positive.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        reference : pandas.DataFrame, optional
            Baseline sample used for comparison.
        scale : HomogeneousClasses, optional
            Previously fitted risk pools applied unchanged to the validation sample.
        n_resamples : int, default=300
            Number of bootstrap samples drawn with replacement.
        block_size : int, optional
            Length of contiguous blocks sampled together to preserve local time dependence.

        Returns
        -------
        ValidationResult
            Summary estimates, diagnostic tables, findings and explanatory notes for the supplied
            frozen predictions.
        """
        d = as_frame(data)
        binary = self.parameter in ("pd", "binary")
        y, p = [d[c].to_numpy(float) for c in (self.observed, self.predicted)]
        w = np.ones(len(d)) if self.exposure is None else d[self.exposure].to_numpy(float)
        if (not len(y) or not np.isfinite([y, p, w]).all() or (w < 0).any() or w.sum() <= 0
                or binary and (not np.isin(y, [0, 1]).all() or ((p < 0) | (p > 1)).any())
                or self.parameter == "ead" and (np.minimum(y, p) < 0).any()):
            raise ValueError("Require complete mature outcomes, valid predictions and nonnegative weights.")
        controls, tables, thresholds = [], {}, self.thresholds
        notes = ["Les seuils sont des règles de revue configurables.",
                 "Le biais vaut prévision moins réalisation. Le bootstrap garde les prédictions fixes."]
        def check(name, value, limit, action, *, minimum=False):
            """Record a minimum or maximum control with a separate unavailable status when the
            estimate is undefined.

            Parameters
            ----------
            name : str
                Human-readable identifier used in tables and diagnostic messages.
            value : float
                Measured diagnostic compared against the technical threshold.
            limit : float
                Threshold on the same scale as the diagnostic.
            action : str
                Proposed remediation for a failed or inconclusive check.
            minimum : bool, default=False
                Interpret the bound as a required minimum instead of a maximum.
            """
            if limit is None:
                return
            status = ("unavailable" if not np.isfinite(value) else "review"
                      if (value < limit if minimum else value > limit) else "ok")
            controls.append(dict(control=name, value=value, criterion="≥" if minimum else "≤",
                                 threshold=limit, status=status, action=action))

        result = _performance(y, p, w, binary)
        check("Taille", len(d), thresholds["min_n"], "Élargir la période de validation.", minimum=True)
        check("D de Somers", result["somers_d"], thresholds["min_d"],
              "Contrôler le classement et le sens des prédictions.", minimum=True)
        check("Effectif pondéré / brut", result["effective_n"]/len(d), thresholds["min_ess_fraction"],
              "Examiner la concentration des expositions.", minimum=True)
        check("Biais absolu", abs(result["bias"]), thresholds["max_bias"], "Revoir le calibrage par segment.")
        check("Impact absolu", abs(result["economic_bias"]), thresholds["max_economic_bias"],
              "Rapprocher les écarts en montant et identifier les principaux contributeurs.")
        if binary:
            tables["Taux bayésien non pondéré"] = bayesian_rate(int(y.sum()), len(y),
                                                              confidence=self.confidence).to_frame().T
            bands = np.minimum((p*10).astype(int),9)
            curve = []
            for k in np.unique(bands):
                ix = bands==k
                if w[ix].sum()>0:
                    curve.append(dict(lower=k/10,upper=(k+1)/10,n=int(ix.sum()),weight=w[ix].sum(),
                                      predicted=np.average(p[ix],weights=w[ix]),
                                      observed=np.average(y[ix],weights=w[ix])))
            tables["Courbe de calibration"] = pd.DataFrame(curve)
        if n_resamples:
            clusters = None if self.cluster is None else d[self.cluster]
            def sample(a, b, weight):
                """Recompute bias, RMSE and directional discrimination on one weighted bootstrap
                sample.

                Parameters
                ----------
                a : array-like
                    Resampled outcomes, predictions and observation weights in corresponding order.
                b : array-like
                    Resampled outcomes, predictions and observation weights in corresponding order.
                weight : array-like
                    Resampled outcomes, predictions and observation weights in corresponding order.
                """
                keys = ["bias","rmse","somers_d"]
                if binary:
                    keys.extend(["auc","gini","ks","calibration_intercept","calibration_slope","brier"])
                if weight.sum() == 0:
                    return dict.fromkeys(keys,np.nan)
                item = credit_metrics(a, b, weights=weight)
                if binary:
                    item.update(_binary_diagnostics(a,b,weight))
                return {k:item[k] for k in keys}
            tables["Incertitude"] = bootstrap_interval(sample, y, p, w, clusters=clusters,
                periods=d[self.period] if block_size and self.period else None,
                block_size=block_size, confidence=self.confidence, n_resamples=n_resamples,
                random_state=self.random_state).summary
            notes.append(f"Intervalles à {self.confidence:.0%} sur {n_resamples} tirages.")
        if self.features:
            info = profile(d[self.features])
            tables["Qualité"] = info
            tables["Méthodes"] = recommend_methods(d, target=self.observed, features=self.features,
                                                  parameter=self.parameter, time_col=self.period)
            check("Taux manquant maximal", info.missing_fraction.max(), thresholds["max_missing"],
                  "Examiner les ruptures de collecte et tester une indisponibilité de variable.")
            copies = sum(d[c].astype(object).equals(d[self.observed].astype(object)) for c in self.features)
            check("Copies exactes de la cible", copies, 0, "Isoler les champs et vérifier leur antériorité.")
        groups = [("Ensemble", [("Tous", np.arange(len(d)))])]
        for field_name in (self.period, self.segment):
            if field_name is not None:
                groups.append((field_name, d.groupby(field_name, observed=True, dropna=False).indices.items()))
        rates = []
        for field_name, subsets in groups:
            for name, ix in track(subsets, "Validation par segment"):
                a, b, weight = y[ix], p[ix], w[ix]
                if not weight.sum():
                    rates.append(dict(axis=field_name, level=str(name), n=len(ix), p_value=np.nan))
                    continue
                metrics = _performance(a, b, weight, binary)
                diff = b-a
                pv = np.nan
                if self.cluster is None and block_size is None:
                    if binary and np.sum(b*(1-b)) > 0:
                        # Independent Bernoulli predictions under the calibration null.
                        se = np.sqrt(_product(weight**2, b*(1-b)))
                        if se and min(b.sum(), (1-b).sum()) >= 5:
                            pv = 2*stats.norm.sf(abs(_product(weight, diff))/se)
                    elif not binary and np.ptp(weight) == 0 and len(diff) > 1 and np.ptp(diff) > 0:
                        pv = stats.ttest_1samp(diff, 0).pvalue
                rates.append(dict(axis=field_name, level=str(name), **metrics, p_value=pv))
        tables["Calibration"] = interpret_tests(pd.DataFrame(rates), test="calibration", effect_col="bias",
                                               materiality=thresholds["max_bias"], alpha=1-self.confidence)
        if reference is not None:
            ref = as_frame(reference)
            if self.period is not None:
                if d[self.period].isna().any() or ref[self.period].isna().any():
                    raise ValueError("Provide complete comparable dates.")
                check("Chevauchement temporel", int(ref[self.period].max() >= d[self.period].min()), 0,
                      "Réserver une période ultérieure indépendante.")
            psi = population_stability_index(ref[self.predicted], d[self.predicted])
            result["psi"] = psi
            check("PSI des scores", psi, thresholds["max_psi"], "Localiser le décalage par variable et par période.")
            if self.features:
                drift = covariate_shift(ref, d, columns=self.features)
                tables["Population"] = interpret_tests(drift, q_col="q_value", effect_col="effect")
                check("PSI maximal des variables", drift.psi.max(), thresholds["max_psi"],
                      "Vérifier le recouvrement des populations avant adaptation.")
            if self.observed in ref:
                changes = concept_drift(ref, d, observed=self.observed, predicted=self.predicted,
                                        alpha=1-self.confidence)
                tables["Dérive conditionnelle"] = changes
                count = (changes.status == "signal").sum() if changes.q_value.notna().any() else np.nan
                check("Signaux conditionnels", count, 0, "Analyser le biais à score constant sur plusieurs cohortes.")
            else:
                notes.append("Sans cibles de référence, la dérive conditionnelle reste indéterminée.")
        if scale is not None:
            if scale.parameter != self.parameter:
                raise ValueError("Wrong validation scale.")
            report = scale.validate(d[self.predicted], d[self.observed], confidence=self.confidence,
                                    subgroups=d[self.segment] if self.segment is not None else None)
            tables.update({"Classes": report.classes, "Séparation": report.adjacent,
                           "Homogénéité": report.within})
            check("Inversions", report.summary.inversions, thresholds["max_inversions"],
                  "Contrôler les effectifs et la persistance des inversions.")
        tables["Règles"] = pd.Series(thresholds, name="threshold").to_frame()
        tables["Fiche de validation"] = pd.Series(dict(parameter=self.parameter, observed=self.observed,
            predicted=self.predicted, exposure=self.exposure, period=self.period, segment=self.segment,
            cluster=self.cluster, predictors=", ".join(self.features), confidence=self.confidence,
            bootstrap_draws=n_resamples, block_size=block_size, seed=self.random_state),
            name="setting").rename_axis("field").to_frame()
        issues = pd.DataFrame(controls, columns=["control","value","criterion","threshold","status","action"])
        actions = issues.loc[issues.status != "ok", ["control","status","action"]].copy()
        tables["Plan de remédiation"] = actions.assign(owner="", due_date="", evidence="", disposition="à instruire")
        return ValidationResult(pd.Series(result), tables, issues, notes)
