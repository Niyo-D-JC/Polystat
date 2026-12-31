"""Multiple imputation, pooled inference and regression distributions."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.linear_model import BayesianRidge, QuantileRegressor
from sklearn.utils.validation import check_is_fitted

from .common import DEFAULT_RANDOM_STATE,finite
from .data import as_frame
from .leakage import aligned
from .progress import track


class MultipleImputer(TransformerMixin,BaseEstimator):
    """Produce m numeric completions using posterior draws in chained Bayesian regressions.

    Fit on training covariates only. transform returns a list of m complete DataFrames.
    Each imputation uses its own seeded chain. Original observations and index are preserved.
    """
    def __init__(self,m=10,*,iterations=10,lower=-np.inf,upper=np.inf,random_state=DEFAULT_RANDOM_STATE):
        """Specify the number of chains, conditional iterations and admissible imputed bounds."""
        self.m,self.iterations,self.lower,self.upper,self.random_state = m,iterations,lower,upper,random_state

    def fit(self,X,y=None):
        """Learn all conditional regressions on numeric predictors with observed support."""
        try:
            from sklearn.impute import IterativeImputer
        except ImportError:
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
        d = as_frame(X).astype(float)
        if (not isinstance(self.m,int) or self.m<2 or d.shape[1]<2 or d.isna().all().any()
                or not isinstance(self.iterations,int) or self.iterations<1 or np.isinf(d).any().any()):
            raise ValueError("At least two chains and two supported numeric predictors required.")
        self.feature_names_in_ = d.columns.to_numpy()
        self.models_ = [IterativeImputer(sample_posterior=True,max_iter=self.iterations,
                        random_state=self.random_state+i,min_value=self.lower,max_value=self.upper,
                        skip_complete=False).fit(d) for i in track(range(self.m),"Imputations multiples")]
        return self

    def transform(self,X):
        """Draw complete tables from independent training chains. Repeating the call reuses the same seeds."""
        from copy import deepcopy
        check_is_fitted(self,"models_")
        d = as_frame(X)
        if set(d)!=set(self.feature_names_in_):
            raise ValueError("Imputation schema mismatch.")
        d = d[list(self.feature_names_in_)].astype(float)
        return [pd.DataFrame(deepcopy(model).transform(d),columns=d.columns,index=d.index)
                for model in self.models_]


def pool_imputations(estimates,variances,*,confidence=.95):
    """Pool scalar parameters column by column using Rubin's large-sample degrees of freedom.

    Rows identify imputations. Supply within-imputation sampling variances, not standard errors.
    A one-dimensional sequence represents estimates for one parameter.
    """
    a,v = pd.DataFrame(estimates,dtype=float),pd.DataFrame(variances,dtype=float)
    if (len(a)<2 or a.empty or not a.index.equals(v.index) or not a.columns.equals(v.columns)
            or not a.columns.is_unique or not a.index.is_unique or not 0<confidence<1
            or not np.isfinite(a).all().all() or not np.isfinite(v).all().all() or (v<0).any().any()):
        raise ValueError("Use aligned finite estimates and nonnegative within-imputation variances.")
    mean,within,between = a.mean(),v.mean(),a.var(ddof=1)
    extra = (1+1/len(a))*between
    total = within+extra
    df = ((len(a)-1)*(1+within/extra.replace(0,np.nan))**2).fillna(np.inf)
    se = np.sqrt(total)
    half = stats.t.ppf((1+confidence)/2,df)*se
    return pd.DataFrame(dict(estimate=mean,within=within,between=between,variance=total,se=se,df=df,
                             lower=mean-half,upper=mean+half,m=len(a)))


class QuantileRegression(RegressorMixin,BaseEstimator):
    """Fit multiple linear conditional quantiles with L1 regularization on a numeric design."""
    def __init__(self,quantiles=(.05,.5,.95),*,alpha=.001):
        """Set strictly ordered quantiles and nonnegative L1 penalty."""
        self.quantiles,self.alpha = quantiles,alpha

    def fit(self,X,y):
        """Fit one independent linear program per requested quantile."""
        d = as_frame(X).astype(float)
        target = aligned(y,d.index,"outcome")
        q = finite(self.quantiles,1)
        if not len(q) or q[0]<=0 or q[-1]>=1 or (np.diff(q)<=0).any() or self.alpha<0:
            raise ValueError("Quantiles must increase strictly inside (0,1).")
        self.feature_names_in_ = d.columns.to_numpy()
        self.models_ = {v:QuantileRegressor(quantile=v,alpha=self.alpha,solver="highs").fit(d,target)
                        for v in track(q,"Régression quantile")}
        return self

    def predict_quantiles(self,X,*,rearrange=True):
        """Report crossings and optionally monotonize fitted quantiles within each observation."""
        check_is_fitted(self,"models_")
        d = as_frame(X)[list(self.feature_names_in_)]
        values = np.column_stack([model.predict(d) for model in self.models_.values()])
        result = pd.DataFrame(np.sort(values,axis=1) if rearrange else values,index=d.index,columns=list(self.models_))
        result.attrs["crossings"] = int((np.diff(values,axis=1)<0).any(axis=1).sum())
        return result

    def predict(self,X):
        """Predict the median when requested, otherwise the closest fitted quantile."""
        values = self.predict_quantiles(X)
        return values.iloc[:,np.argmin(abs(values.columns.to_numpy()-.5))].to_numpy()


class BayesianRegression(RegressorMixin,BaseEstimator):
    """Empirical Bayes Gaussian linear regression with a Gaussian prior on slopes.

    Center the training features and outcome. Intercept is treated as fixed at the
    training mean. Hyperparameter and model selection uncertainty are excluded.
    """
    def fit(self,X,y):
        """Estimate prior and noise precision by evidence maximization on complete numeric data."""
        d = as_frame(X).astype(float)
        z = aligned(y,d.index,"response").astype(float)
        self.feature_names_in_,self.center_,self.mean_ = d.columns.to_numpy(),d.mean(),z.mean()
        self.model_ = BayesianRidge(fit_intercept=False).fit(d-self.center_,z-self.mean_)
        self.coef_ = self.model_.coef_.copy()
        self.covariance_ = pd.DataFrame(self.model_.sigma_,index=d.columns,columns=d.columns)
        return self

    def predict(self,X):
        """Return posterior mean predictions."""
        check_is_fitted(self,"model_")
        d = as_frame(X)[list(self.feature_names_in_)]
        return self.mean_+self.model_.predict(d-self.center_)

    def interval(self,X,*,confidence=.95,predictive=True):
        """Return Gaussian intervals for future observations or the conditional mean alone."""
        if not 0<confidence<1:
            raise ValueError("Confidence must lie in (0,1).")
        mean = self.predict(X)
        d = as_frame(X)[list(self.feature_names_in_)]
        z = (d-self.center_).to_numpy(float)
        variance = np.einsum("ij,jk,ik->i",z,self.model_.sigma_,z)
        sd = np.sqrt(np.maximum(0,variance)+(1/self.model_.alpha_ if predictive else 0))
        half = stats.norm.ppf((1+confidence)/2)*sd
        return pd.DataFrame(dict(estimate=mean,sd=sd,lower=mean-half,upper=mean+half),index=d.index)
