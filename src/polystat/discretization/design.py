"""Fold-local numerical design matrices with unscaled, treatment-coded class indicators."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from ..common import DEFAULT_RANDOM_STATE
from ..features import RobustPreprocessor
from .encoder import Discretizer


def configured(options, target, seed, encoding):
    """Resolve a model's discretization policy while enforcing the outcome and contrast convention.

    Parameters
    ----------
    options : bool, str, mapping or Discretizer
        Global discretization options or a configured transformer.
    target : str
        Response family, one of pd, binary, lgd, ccf, ead or continuous.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    encoding : str
        Use bins for codes, onehot for nonreference indicators, woe for binary evidence or mean for
        the fitted group mean.

    Returns
    -------
    Discretizer
        Binning specification with the target and output representation required by the downstream
        estimator.
    """
    if isinstance(options,Discretizer):
        obj = clone(options)
        if (obj.target in ("binary","pd")) != (target in ("binary","pd")):
            raise ValueError("Type de cible incompatible avec la discrétisation.")
        return obj.set_params(target=target,encoding=encoding)
    if options is True:
        options = {}
    if isinstance(options,str):
        options = {"method":options}
    if not isinstance(options,dict) or set(options) & {"target","encoding"}:
        raise ValueError("Fournir une méthode ou un dictionnaire sans target ni encoding. Le modèle fixe ces deux options.")
    return Discretizer(target,encoding=encoding,**{"random_state":seed,**options})


class BinnedDesign(TransformerMixin,BaseEstimator):
    """Combine reference contrasts for binned variables and ordinary preprocessing for remaining fields.

    Parameters
    ----------
    target : str
        Response family, one of pd, binary, lgd, ccf, ead or continuous.
    options : bool, str, mapping or Discretizer, default=True
        Global discretization options or a configured transformer.
    encoding : str, default='onehot'
        Use bins for codes, onehot for nonreference indicators, woe for binary evidence or mean for
        the fitted group mean.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    discretizer_ : Discretizer
        Training-derived cut points and references when binning is active.
    revision_ : int
        Version of the fitted rules used to detect manual changes after fitting.
    other_ : object
        Transformer for retained fields outside the selected binning set.
    remaining_ : sequence of str
        Fields excluded from discretization but kept for modeling.
    names_ : sequence of str
        Names of encoded predictors presented to the model.
    """

    def __init__(self, target, options=True, *, encoding="onehot", random_state=DEFAULT_RANDOM_STATE):
        """Use reference indicators for regression or centered WoE contrasts for a scorecard.

        Parameters
        ----------
        target : str
            Response family, one of pd, binary, lgd, ccf, ead or continuous.
        options : bool, str, mapping or Discretizer, default=True
            Global discretization options or a configured transformer.
        encoding : str, default='onehot'
            Use bins for codes, onehot for nonreference indicators, woe for binary evidence or mean
            for the fitted group mean.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.target, self.options = target,options
        self.encoding, self.random_state = encoding,random_state

    def fit(self,X,y):
        """Fit bins and a separate encoder for unselected variables, leaving contrasts unscaled.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        y : array-like
            Response in the same row order as X. Exclude it from the predictors.

        Returns
        -------
        BinnedDesign
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        disc = configured(self.options,self.target,self.random_state,self.encoding).fit(X,y)
        self.discretizer_ = disc
        self.revision_ = disc.revision_
        self.other_ = [c for c in X if c not in disc.columns_]
        self.remaining_ = None
        if self.other_:
            self.remaining_ = RobustPreprocessor(columns=self.other_,gaussian=False,quantiles=(0.,1.))
            try:
                self.remaining_.fit(X[self.other_])
            except ValueError as exc:
                if str(exc) != "No supported feature.":
                    raise
                self.remaining_ = None
        self.names_ = np.asarray(list(self.transform(X.iloc[:1])),object)
        if len(set(self.names_)) != len(self.names_):
            raise ValueError("Collision entre les noms de variables et les contrastes.")
        return self

    def transform(self,X):
        """Return treatment contrasts or reference-centered WoE together with remaining numeric inputs.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.

        Returns
        -------
        object
            Encoded groups and remaining transformed fields in the fitted design order.
        """
        self.check_revision()
        disc = self.discretizer_
        design = disc.transform(X).drop(columns=self.other_)
        if self.encoding == "woe":
            for c,ref in disc.references_.items():
                design[c] -= disc.tables_[c].loc[ref,"woe"]
        if self.remaining_ is not None:
            data = self.remaining_.transform(X[self.other_])
            extras = pd.DataFrame(data,index=X.index,columns=self.remaining_.get_feature_names_out())
            design = pd.concat([design,extras],axis=1)
        if not len(design.columns):
            raise ValueError("Aucune variable exploitable après discrétisation.")
        return design

    def check_revision(self):
        """Prevent using fitted coefficients after changing their class meanings or references."""
        check_is_fitted(self,"discretizer_")
        if self.discretizer_.revision_ != self.revision_:
            raise ValueError("Classes ou référence modifiées. Réajuster le modèle avec la partition révisée.")

    def get_feature_names_out(self,input_features=None):
        """Expose the exact order of columns consumed by the fitted estimator.

        Parameters
        ----------
        input_features : sequence of str, optional
            Accepted for estimator compatibility. Output names are taken from the fitted state,
            regardless of this argument.

        Returns
        -------
        array-like
            Output labels aligned with the design columns.
        """
        check_is_fitted(self,"names_")
        return self.names_.copy()


def contrast_table(design, model, log_link):
    """Translate model coefficients to conditional differences relative to each omitted category.

    Parameters
    ----------
    design : BinnedDesign
        Fitted predictor expansion retaining each variable’s reference category.
    model : estimator
        Model used to compute predictions for the requested sample.
    log_link : bool
        Exponentiate coefficient differences for interpreting contrasts on a multiplicative scale.

    Returns
    -------
    pandas.DataFrame
        Group effects relative to the reference, indexed by predictor and bin. The omitted group
        defines zero difference.
    """
    if design is None or not hasattr(design,"discretizer_") or not hasattr(model,"coef_"):
        raise ValueError("Les contrastes nécessitent un modèle linéaire ajusté avec discrétisation.")
    design.check_revision()
    coef = dict(zip(design.get_feature_names_out(),np.ravel(model.coef_)))
    frames = []
    for c,t in design.discretizer_.tables_.items():
        frame = t[["description","reference","n","target_mean","delta_vs_reference"]].copy()
        if design.encoding == "woe":
            frame["effect"] = coef[c]*t.woe_vs_reference
        else:
            frame["effect"] = [0. if ref else coef[f"{c}__{b}"] for b,ref in t.reference.items()]
        frame.loc[frame.n == 0,"effect"] = np.nan
        if log_link:
            frame["odds_ratio"] = np.exp(frame.effect)
        frames.append(frame.assign(variable=c).reset_index())
    return pd.concat(frames,ignore_index=True).set_index(["variable","bin"])
