"""Link PD, default-conditional severity and exposure at a common horizon."""
from ..progress import track
from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from ..common import finite
from ..scorecard import binary_metrics
from .exposure import ead_from_ccf, expected_loss, realized_ccf
from .models import PDModel, LGDModel, CCFModel, EADModel, credit_metrics, _check_data
from .classes import HomogeneousClasses


class CreditRiskModel(BaseEstimator):
    """Fit explicitly selected features, with rates and amounts in separate units.

    features may be a shared list or a mapping per component (pd, lgd, ccf or ead).
    Supply realized EAD on defaults. LGD may be missing on open workouts only when
    a closed_col flag explicitly distinguishes those cases. A direct EAD estimator
    replaces the CCF branch when ead_model is supplied.

    Parameters
    ----------
    features : dict
        Map each modeled parameter to its predictors available at the assessment date.
    default_col : str
        Realized default flag, 1 for default and 0 for no default.
    lgd_col : str
        Loss given default per unit of exposure, expressed as a fraction.
    ead_col : str
        Exposure at default in monetary units.
    drawn_col : str, optional
        Drawn balance at the observation date, in facility currency.
    limit_col : str, optional
        Contractual credit limit in the same currency as the drawn balance.
    closed_col : str, optional
        Indicator identifying resolved workouts with a final observed loss.
    pd_model : PDModel, optional
        Binary estimator trained on the full eligible population.
    lgd_model : LGDModel, optional
        Loss estimator trained on defaults with an observed loss.
    ccf_model : CCFModel, optional
        Conversion estimator for revolving facilities with available undrawn credit.
    ead_model : EADModel, optional
        Direct exposure estimator for modeling the amount at default.
    min_undrawn : float, default=0.0
        Minimum unused credit in currency units. Exclude smaller denominators from CCF estimation.

    Attributes
    ----------
    models_ : object
        Component estimators fitted on their respective training samples.
    features_ : mapping
        Predictor fields used by each fitted risk component.
    counts_ : mapping
        Eligible training sample sizes by risk component.
    classes_ : mapping
        Pools fitted by fit_classes on a separate calibration sample.
    """
    def __init__(self, features, *, default_col, lgd_col, ead_col, drawn_col=None,
                 limit_col=None, closed_col=None, pd_model=None, lgd_model=None,
                 ccf_model=None, ead_model=None, min_undrawn=0.):
        """Map pre-outcome predictors, default and conditional outcomes, exposure limits and optional
        closure flags. Configure component estimators and the minimum unused credit eligible for
        CCF estimation.

        Parameters
        ----------
        features : dict
            Map each modeled parameter to its predictors available at the assessment date.
        default_col : str
            Realized default flag, 1 for default and 0 for no default.
        lgd_col : str
            Loss given default per unit of exposure, expressed as a fraction.
        ead_col : str
            Exposure at default in monetary units.
        drawn_col : str, optional
            Drawn balance at the observation date, in facility currency.
        limit_col : str, optional
            Contractual credit limit in the same currency as the drawn balance.
        closed_col : str, optional
            Indicator identifying resolved workouts with a final observed loss.
        pd_model : PDModel, optional
            Binary estimator trained on the full eligible population.
        lgd_model : LGDModel, optional
            Loss estimator trained on defaults with an observed loss.
        ccf_model : CCFModel, optional
            Conversion estimator for revolving facilities with available undrawn credit.
        ead_model : EADModel, optional
            Direct exposure estimator for modeling the amount at default.
        min_undrawn : float, default=0.0
            Minimum unused credit in currency units. Exclude smaller denominators from CCF
            estimation.
        """
        self.features = features
        self.default_col = default_col
        self.lgd_col = lgd_col
        self.ead_col = ead_col
        self.drawn_col = drawn_col
        self.limit_col = limit_col
        self.closed_col = closed_col
        self.pd_model = pd_model
        self.lgd_model = lgd_model
        self.ccf_model = ccf_model
        self.ead_model = ead_model
        self.min_undrawn = min_undrawn

    def _schema(self, data):
        """Resolve parameter-specific predictor columns and reject missing fields and outcome
        leakage.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        """
        if self.ead_model is not None and self.ccf_model is not None:
            raise ValueError("Choose either direct EAD or conversion by CCF.")
        exposure = "ccf" if self.ead_model is None else "ead"
        roles = [self.default_col, self.lgd_col, self.ead_col]
        if self.closed_col is not None:
            roles.append(self.closed_col)
        targets = set(roles)
        if exposure == "ccf":
            roles += [self.drawn_col, self.limit_col]
        if None in roles or len(set(roles)) != len(roles):
            raise ValueError("Provide distinct outcome columns and, for CCF, drawn and limit columns.")
        _check_data(data, columns=roles)
        groups = ("pd", "lgd", exposure)
        spec = self.features
        if not isinstance(spec, Mapping):
            spec = dict.fromkeys(groups, spec)
        if set(spec) != set(groups):
            raise ValueError(f"Provide features for {groups}.")
        fields = {}
        for name, cols in spec.items():
            cols = [cols] if isinstance(cols, str) else list(cols)
            if not cols or len(set(cols)) != len(cols) or targets.intersection(cols):
                raise ValueError("Use distinct pre-outcome predictors only.")
            _check_data(data, columns=cols)
            fields[name] = cols
        return fields

    def _outcomes(self, data):
        """Extract the default population and validate the realized conditional outcomes used by each
        estimator.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        """
        labels = finite(data[self.default_col], 1)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("All rows must have a mature binary default label.")
        defaults = labels == 1
        resolved = defaults.copy()
        if self.closed_col is not None:
            closed = finite(data.loc[defaults, self.closed_col], 1)
            if not np.isin(closed, [0, 1]).all():
                raise ValueError("Require a binary closed flag on defaults.")
            resolved[defaults] = closed.astype(bool)
        ead = finite(data.loc[defaults, self.ead_col], 1)
        if (ead < 0).any():
            raise ValueError("Invalid observed EAD.")
        lgd = finite(data.loc[resolved, self.lgd_col], 1)
        return labels, defaults, resolved, lgd, ead

    def _conversion(self, data, defaults, ead):
        """Derive realized conversion factors on eligible defaults with sufficient unused commitment.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        defaults : array-like
            Boolean mask identifying defaulted facilities.
        ead : float or array-like
            Exposure at default in currency units, on the same basis as related cash flows.
        """
        return realized_ccf(data.loc[defaults, self.drawn_col].to_numpy(),
                            data.loc[defaults, self.limit_col].to_numpy(), ead,
                            min_undrawn=self.min_undrawn)

    def fit(self, data):
        """Fit PD on eligible contracts and conditional estimators on their respective default
        populations. Return the fitted portfolio model.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.

        Returns
        -------
        CreditRiskModel
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        fields = self._schema(data)
        labels, defaults, resolved, lgd, ead = self._outcomes(data)
        if not resolved.any() or defaults.all():
            raise ValueError("Need non-defaults and completed default workouts.")
        exposure = "ccf" if "ccf" in fields else "ead"
        target = ead
        usable = defaults.copy()
        if exposure == "ccf":
            ratios = self._conversion(data, defaults, ead)
            usable[defaults] = np.isfinite(ratios)
            target = ratios[np.isfinite(ratios)]
            if not usable.any():
                raise ValueError("No usable CCF observations. Consider a direct EADModel.")
        specs = {"pd": (self.pd_model, PDModel(), np.ones(len(data), bool), labels),
                 "lgd": (self.lgd_model, LGDModel(), resolved, lgd),
                 exposure: (self.ccf_model, CCFModel(), usable, target) if exposure == "ccf"
                 else (self.ead_model, EADModel(), usable, target)}
        fitted = {}
        for name, (given, default, mask, outcome) in track(specs.items(), "Paramètres de crédit"):
            model = default if given is None else clone(given)
            fitted[name] = model.fit(data.loc[mask, fields[name]], outcome)
        self.models_ = fitted
        self.__dict__.pop("classes_", None)
        self.features_ = fields
        self.counts_ = {"pd": len(data), "defaults": int(defaults.sum()),
                        "lgd": int(resolved.sum()), exposure: int(usable.sum())}
        return self

    def calibrate_pd(self, data, method="intercept"):
        """Recalibrate only PD on a separate mature cohort.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        method : str, default='intercept'
            Use intercept to shift log odds or isotonic for a monotone probability recalibration.

        Returns
        -------
        CreditRiskModel
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        check_is_fitted(self, "models_")
        self.models_["pd"].calibrate(data[self.features_["pd"]], data[self.default_col], method)
        self.__dict__.pop("classes_", None)
        return self

    def predict(self, data, *, margins=None):
        """Apply optional nonnegative additive shifts before recomputing EAD and EL.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        margins : dict, optional
            Additive conservatism adjustments by parameter, aligned to the scoring rows.

        Returns
        -------
        pandas.DataFrame
            Component estimates and expected loss per facility. The el column is the product of the
            fitted PD, LGD and EAD.
        """
        check_is_fitted(self, "models_")
        margins = {} if margins is None else margins
        if set(margins).difference(self.models_):
            raise ValueError("Margin keys must match fitted components.")
        out = pd.DataFrame(index=data.index)
        for key, model in self.models_.items():
            cols = self.features_[key]
            _check_data(data, columns=cols)
            delta = margins.get(key, 0.)
            if isinstance(delta, pd.Series) and not delta.index.equals(data.index):
                raise ValueError("Margin index must match the scoring rows.")
            delta = np.asarray(delta, float)
            if (delta.shape not in ((), (len(data),)) or not np.isfinite(delta).all()
                    or (delta < 0).any()):
                raise ValueError("Margins must be nonnegative scalars or aligned vectors.")
            out[key] = model.predict(data[cols]) + delta
        out["pd"] = out["pd"].clip(upper=1.)
        if "ccf" in out:
            _check_data(data, columns=[self.drawn_col, self.limit_col])
            drawn = pd.to_numeric(data[self.drawn_col], errors="raise")
            limit = pd.to_numeric(data[self.limit_col], errors="raise")
            out["ead"] = ead_from_ccf(drawn, limit, out["ccf"])
            out.loc[limit <= drawn, "ccf"] = np.nan
        out["el"] = expected_loss(out["pd"], out["lgd"], out["ead"])
        return out

    def _samples(self, data, p):
        """Yield parameter-specific evaluation samples combining known outcomes with their aligned
        predictions.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        p : pandas.DataFrame
            Predicted risk components aligned with the validation sample.
        """
        labels, defaults, resolved, lgd, ead = self._outcomes(data)
        yield "pd", np.ones(len(data), bool), labels
        if defaults.any():
            yield "ead", defaults, ead
            if "ccf" in p:
                ratios = self._conversion(data, defaults, ead)
                valid = np.isfinite(ratios)
                if valid.any():
                    usable = defaults.copy()
                    usable[defaults] = valid
                    yield "ccf", usable, ratios[valid]
        if resolved.any():
            yield "lgd", resolved, lgd
        if np.array_equal(defaults, resolved):
            losses = np.zeros(len(data))
            losses[defaults] = ead * lgd
            yield "el", np.ones(len(data), bool), losses

    def evaluate(self, data):
        """Check errors and discrimination on eligible observations per component.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.

        Returns
        -------
        pandas.DataFrame
            Performance per risk component using its own eligible observations. Compare sample
            counts before comparing errors.
        """
        p = self.predict(data)
        rows = {}
        for key, mask, outcome in self._samples(data, p):
            rows[key] = credit_metrics(outcome, p.loc[mask, key])
            if key == "pd" and np.unique(outcome).size == 2:
                rows[key].update(binary_metrics(outcome, p["pd"]))
        return pd.DataFrame.from_dict(rows, orient="index")

    def fit_classes(self, data, *, settings=None):
        """Fit separate ordered scales on a labelled calibration cohort.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        settings : dict, optional
            Per-parameter options passed to HomogeneousClasses.

        Returns
        -------
        CreditRiskModel
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        p = self.predict(data)
        settings = {} if settings is None else settings
        required = set(p.columns) - {"el"}
        if set(settings) - required:
            raise ValueError("Class settings must refer to fitted components.")
        fitted = {}
        for key, mask, outcome in self._samples(data, p):
            if key in required:
                spec = HomogeneousClasses(key, **settings.get(key, {}))
                fitted[key] = spec.fit(p.loc[mask, key], outcome)
        if set(fitted) != required:
            raise ValueError(f"No calibration outcomes for {required - set(fitted)}.")
        self.classes_ = fitted
        return self

    def predict_classes(self, data):
        """Assign classes without outcomes. Leave undefined conversion factors ungraded.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.

        Returns
        -------
        pandas.DataFrame
            Previously fitted risk group of each facility for each available component.
        """
        check_is_fitted(self, "classes_")
        p = self.predict(data)
        result = pd.DataFrame(index=data.index)
        for key, spec in self.classes_.items():
            available = p[key].notna()
            column = key + "_class"
            result[column] = pd.Series(pd.NA, index=data.index, dtype="string")
            if available.any():
                result.loc[available, column] = spec.transform(p.loc[available, key]).to_numpy()
        return result

    def validate_classes(self, data, *, subgroup_cols=(), tolerances=None, **kwargs):
        """Check frozen scales on an independent cohort, using only eligible rows.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        subgroup_cols : sequence of str, default=()
            Fields defining subpopulations for within-class tests.
        tolerances : dict, optional
            Maximum calibration deviations by parameter, in the corresponding parameter units.
        **kwargs : dict
            Additional arguments for HomogeneousClasses.validate.

        Returns
        -------
        dict
            ClassValidation results keyed by component. Each assessment uses its corresponding
            observed outcomes.
        """
        check_is_fitted(self, "classes_")
        tolerances = {} if tolerances is None else tolerances
        if set(tolerances).difference(self.classes_):
            raise ValueError("Specify tolerances only for calibrated parameters.")
        if isinstance(subgroup_cols, str):
            subgroup_cols = [subgroup_cols]
        p = self.predict(data)
        return {key: self.classes_[key].validate(p.loc[mask, key], outcome,
                    subgroups=data.loc[mask, list(subgroup_cols)], tolerance=tolerances.get(key), **kwargs)
                for key, mask, outcome in self._samples(data, p) if key in self.classes_}
