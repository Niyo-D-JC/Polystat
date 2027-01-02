"""Statistical profiling, association screening and explicit inferential summaries."""
from .acceleration.kernels import product as _product, quadratic_rows
from .acceleration.runtime import accelerated
from .progress import track
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator
from .common import StatisticalSummary,bh,significance,finite,binary

def _numeric(x):
    """Convert a series to numeric values and mark invalid or nonfinite observations as missing.

    Parameters
    ----------
    x : array-like
        Values to inspect for numeric compatibility.
    """
    return pd.to_numeric(x,errors="coerce").replace([np.inf,-np.inf],np.nan)

def profile(data):
    """Summarize each column's data type, missingness, cardinality and distribution in a
    predictor-level DataFrame.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.

    Returns
    -------
    pandas.DataFrame
        Per-variable types, support and missingness diagnostics indexed by field.
    """
    rows=[]
    for c in data:
        s=data[c]; numeric=pd.api.types.is_numeric_dtype(s)
        a=_numeric(s) if numeric else s
        v=a.dropna(); counts=v.value_counts()
        rows.append({"feature":c,"dtype":str(s.dtype),"n":len(s),"missing":int(s.isna().sum()),"invalid_infinite":int(a.isna().sum()-s.isna().sum()),"missing_fraction":float(a.isna().mean()),"unique":int(v.nunique()),"dominant_fraction":float(counts.iloc[0]/len(s)) if len(v) else np.nan,"mean":v.mean() if numeric and len(v) else np.nan,"median":v.median() if numeric and len(v) else np.nan,"std":v.std() if numeric and len(v)>1 else np.nan})
    return pd.DataFrame(rows).set_index("feature")

def _adjust(df,alpha):
    """Add multiplicity-adjusted q-values and significance decisions using the requested false
    discovery threshold.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    alpha : float
        Test size as a fraction. Smaller values require stronger evidence against the null.
    """
    if df.empty: return df.assign(q_value=pd.Series(dtype=float),significant=pd.Series(dtype=bool))
    df["q_value"]=bh(df["p_value"]); df["significant"]=df.q_value<alpha; return df
def kruskal_screen(X,y,features=None,alpha=.05):
    """Compare each numeric variable across observed response groups using Kruskal–Wallis. Return
    sample sizes, H, effect size and multiplicity-adjusted tests, retaining undefined cases.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    features : sequence of str, optional
        Names of the variables to use, in design order.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.

    Returns
    -------
    pandas.DataFrame
        Rank statistics and significance results by predictor. A small adjusted p-value suggests
        distributional differences across groups.
    """
    y=pd.Series(np.asarray(y),index=X.index); rows=[]
    for c in track(features if features is not None else X.select_dtypes(include=np.number).columns, "Tests de rang"):
        a=_numeric(X[c]); valid=a.notna()&y.notna(); v=a[valid]; z=y[valid]
        groups=[v[z==k].to_numpy() for k in z.unique()]; n=len(v); k=len(groups)
        h=p=eff=np.nan
        if k>=2 and n>k and v.nunique()>1:
            h,p=stats.kruskal(*groups); eff=max(0,(h-k+1)/(n-k))
        rows.append({"feature":c,"n":n,"groups":k,"H":h,"p_value":p,"epsilon_squared":eff})
    return _adjust(pd.DataFrame(rows,columns=["feature","n","groups","H","p_value","epsilon_squared"]),alpha).sort_values("H",ascending=False,na_position="last")
def elbow_features(table):
    """Find a descriptive cutoff at the largest drop in ordered finite Kruskal–Wallis statistics and
    return the leading feature names.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.

    Returns
    -------
    list
        Names retained before the largest observed change in the ranked diagnostic.
    """
    a=table.dropna(subset=["H"]).sort_values("H",ascending=False)
    if len(a)<=1: return a.feature.tolist()
    drop=-np.diff(a.H.to_numpy()); return a.feature.iloc[:int(np.argmax(drop))+1].tolist()
def categorical_associations(X,columns=None,alpha=.05):
    """Test each categorical pair for association on available cases and report contingency effect
    sizes and adjusted significance.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.

    Returns
    -------
    pandas.DataFrame
        Pairwise contingency tests and association measures. Assess sparse cells before interpreting
        significance.
    """
    rows=[]
    for a,b in track(combinations(columns if columns is not None else list(X),2), "Associations"):
        tab=pd.crosstab(X[a].astype("string").fillna("<MISSING>"),X[b].astype("string").fillna("<MISSING>"))
        n=tab.to_numpy().sum(); r,k=tab.shape
        chi=p=v=min_expected=np.nan; df=0
        if n>1 and min(r,k)>1:
            chi,p,df,expected=stats.chi2_contingency(tab,correction=False)
            min_expected=expected.min()
            phi=max(0,chi/n-(k-1)*(r-1)/(n-1))
            den=min(r-1-(r-1)**2/(n-1),k-1-(k-1)**2/(n-1))
            v=np.sqrt(phi/den) if den>0 else np.nan
        rows.append({"feature_1":a,"feature_2":b,"n":n,"chi2":chi,"df":df,"p_value":p,"cramers_v_corrected":v,"min_expected":min_expected})
    return _adjust(pd.DataFrame(rows,columns=["feature_1","feature_2","n","chi2","df","p_value","cramers_v_corrected","min_expected"]),alpha).sort_values("cramers_v_corrected",ascending=False)
def correlations(X,columns=None,method="pearson",alpha=.05):
    """Compute pairwise-complete Pearson or Spearman correlations, sample sizes and adjusted
    p-values, sorted by absolute association.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    method : str, default='pearson'
        Use pearson for linear association or spearman for rank association.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.

    Returns
    -------
    pandas.DataFrame
        Signed association, support and significance by pair. A negative sign denotes movement in
        opposite directions.
    """
    if method not in ("pearson","spearman"): raise ValueError("Method must be pearson or spearman.")
    rows=[]
    for a,b in track(combinations(columns if columns is not None else list(X.select_dtypes(include=np.number)),2), "Corrélations"):
        v=pd.concat([_numeric(X[a]),_numeric(X[b])],axis=1).dropna(); r=p=np.nan
        if len(v)>2 and v.iloc[:,0].nunique()>1 and v.iloc[:,1].nunique()>1:
            r,p=(stats.pearsonr if method=="pearson" else stats.spearmanr)(v.iloc[:,0],v.iloc[:,1])
        rows.append({"feature_1":a,"feature_2":b,"n":len(v),"correlation":r,"p_value":p})
    return _adjust(pd.DataFrame(rows,columns=["feature_1","feature_2","n","correlation","p_value"]),alpha).sort_values("correlation",key=abs,ascending=False)
@accelerated
def vif(X):
    """Return variance inflation factors from auxiliary regressions on a complete numeric design.
    Perfect collinearity can produce infinity.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.

    Returns
    -------
    pandas.Series
        Variance inflation relative to an orthogonal design. Values near one imply little linear
        redundancy.
    """
    a=np.asarray(X,float)
    if a.ndim!=2 or not np.isfinite(a).all() or len(a)<3: raise ValueError("Complete numeric data required.")
    names=list(X.columns) if hasattr(X,"columns") else list(range(a.shape[1])); out=[]
    # One inverse correlation matrix suffices for a well-conditioned, complete design.
    # Retain the auxiliary regressions for constants, aliases and near singularity.
    if 0 < a.shape[1] < len(a):
        centered = a-a.mean(axis=0)
        sizes = np.linalg.norm(centered,axis=0)
        if np.all(sizes > 0):
            centered /= sizes
            gram = _product(centered.T, centered)
            if np.linalg.cond(gram) < 1e7:
                return pd.Series(np.diag(np.linalg.inv(gram)),index=names,name="VIF")
    for j in track(range(a.shape[1]), "Colinéarité"):
        y=a[:,j]; z=np.c_[np.ones(len(a)),np.delete(a,j,axis=1)]; residual=y-_product(z, np.linalg.lstsq(z,y,rcond=None)[0]); total=np.sum((y-y.mean())**2)
        rss = _product(residual, residual)
        out.append(np.inf if total<=0 or rss<=1e-14*total else total/rss)
    return pd.Series(out,index=names,name="VIF")

class DataDiagnostics:
    """Bind a dataset and optional response to reusable quality, screening and summary operations.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    target : str, optional
        Name of the response column to be explained or predicted.
    """
    def __init__(self,data,target=None):
        """Retain input observations and the optional response for subsequent diagnostics.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        target : str, optional
            Name of the response column to be explained or predicted.
        """
        self.data=data.copy(); self.target=target
    def profile(self):
        """Return the per-column quality and distribution profile of the stored data.

        Returns
        -------
        pandas.DataFrame
            Per-variable types, support and missingness diagnostics indexed by field.
        """
        return profile(self.data)
    def screen(self,alpha=.05):
        """Apply univariate rank tests against the configured response using the supplied
        significance level.

        Parameters
        ----------
        alpha : float, default=0.05
            Test size as a fraction. Smaller values require stronger evidence against the null.

        Returns
        -------
        dict
            Numeric screening and categorical association tables computed separately.
        """
        if self.target is None: raise ValueError("Specify a target.")
        X=self.data.drop(columns=self.target); y=self.data[self.target]; cat=[c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
        return {"numeric":kruskal_screen(X,y,alpha=alpha),"categorical":categorical_associations(self.data,[self.target,*cat],alpha) if cat else pd.DataFrame(),"correlation":correlations(X,alpha=alpha)}
    def summary(self):
        """Assemble quality indicators and available screening results in a StatisticalSummary.

        Returns
        -------
        StatisticalSummary
            Estimates, supporting tables and interpretation notes for console or notebook display.
        """
        tables={"Variable profile":self.profile()}
        if self.target: tables.update(self.screen())
        return StatisticalSummary("Data diagnostics",{"Observations":len(self.data),"Variables":len(self.data.columns)},tables,["p-values adjusted by Benjamini–Hochberg within each table.","Sparse contingency tables may invalidate asymptotic chi-square p-values. Associations are not causation."])

class InferenceRegression(BaseEstimator):
    """OLS with classical or HC3 covariance, or unpenalized binary logit (model-based covariance).

    Parameters
    ----------
    family : str, default='gaussian'
        Gaussian linear regression (gaussian) or binary logistic regression (binomial).
    covariance : str, default='classical'
        Coefficient covariance estimator, classical or hc3 for heteroskedasticity-robust linear
        inference.
    fit_intercept : bool, default=True
        Include an unpenalized constant column in the fitted design.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    max_iter : int, default=500
        Upper bound on numerical optimization iterations.

    Attributes
    ----------
    names_ : sequence
        Design terms in coefficient order.
    n_ : int
        Number of observations contributing to the fit.
    df_ : int
        Residual degrees of freedom used for inference.
    params_ : array-like
        Coefficient values including the intercept when fitted.
    statistics_ : mapping
        Sample size, fit statistics and model-level diagnostics.
    residuals_ : array-like
        Differences between observed and fitted values on the estimation sample.
    notes_ : sequence
        Assumptions and cautions attached to the inferential output.
    cov_ : 2D array-like
        Estimated coefficient covariance matrix with squared standard errors on the diagonal.
    coefficients_ : pandas.DataFrame
        Coefficient estimates and inferential statistics by model term.
    """
    def __init__(self,family="gaussian",covariance="classical",fit_intercept=True,confidence=.95,max_iter=500):
        """Configure Gaussian or binomial regression, covariance estimator, intercept, confidence
        level and numerical iteration limit.

        Parameters
        ----------
        family : str, default='gaussian'
            Gaussian linear regression (gaussian) or binary logistic regression (binomial).
        covariance : str, default='classical'
            Coefficient covariance estimator, classical or hc3 for heteroskedasticity-robust linear
            inference.
        fit_intercept : bool, default=True
            Include an unpenalized constant column in the fitted design.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
        max_iter : int, default=500
            Upper bound on numerical optimization iterations.
        """
        self.family=family; self.covariance=covariance; self.fit_intercept=fit_intercept; self.confidence=confidence; self.max_iter=max_iter
    def _design(self,X):
        """Form the numeric model matrix with the configured intercept and fitted column convention.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        """
        x=finite(X,2); return np.c_[np.ones(len(x)),x] if self.fit_intercept else x
    @accelerated
    def fit(self,X,y):
        """Fit coefficients and their covariance to aligned predictors and outcomes. Store inference
        diagnostics for summary and return self.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : array-like
            Response in the same row order as X. Exclude it from the predictors.

        Returns
        -------
        InferenceRegression
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        Z=self._design(X); y=finite(y,1); n,p=Z.shape
        if len(y)!=n or n<=p or np.linalg.matrix_rank(Z)<p or not 0<self.confidence<1: raise ValueError("Full rank, n>p and valid confidence required.")
        names=list(X.columns) if hasattr(X,"columns") else [f"x{i}" for i in range(np.asarray(X).shape[1])]
        self.names_=(["(Intercept)"] if self.fit_intercept else [])+names; self.n_,self.df_=n,n-p
        if self.family=="gaussian":
            self.params_=np.linalg.lstsq(Z,y,rcond=None)[0]; residual=y-_product(Z, self.params_); rss=_product(residual, residual)
            if rss<=np.finfo(float).eps: raise ValueError("Degenerate residual variance.")
            B=np.linalg.inv(_product(Z.T, Z)); h=quadratic_rows(Z,B)
            if self.covariance=="hc3": cov=_product(_product(B, _product(Z.T, Z*(residual/np.maximum(1-h,1e-10))[:,None]**2)), B)
            elif self.covariance=="classical": cov=B*rss/(n-p)
            else: raise ValueError("Unknown covariance.")
            tss=np.sum((y-y.mean())**2) if self.fit_intercept else _product(y, y); r2=1-rss/tss if tss>0 else np.nan
            ll=-n/2*(np.log(2*np.pi*rss/n)+1); k=p+1; df_model=p-int(self.fit_intercept)
            f=((tss-rss)/df_model)/(rss/(n-p)) if df_model and tss>=rss else np.nan
            self.statistics_={"Observations":n,"Residual df":n-p,"Residual standard error":np.sqrt(rss/(n-p)),"R-squared":r2,"Adjusted R-squared":1-(1-r2)*(n-int(self.fit_intercept))/(n-p),"F statistic (classical)":f,"F p-value (classical)":stats.f.sf(f,df_model,n-p) if np.isfinite(f) else np.nan,"Log likelihood":ll,"AIC":2*k-2*ll,"BIC":np.log(n)*k-2*ll}
            self.residuals_=residual; dist=stats.t(df=n-p); self.notes_=["HC3 coefficient intervals use a t approximation; the reported F test is classical." if self.covariance=="hc3" else "Classical normal-error OLS inference.","Residual degrees of freedom are n minus rank of design."]
        elif self.family=="binomial":
            y=binary(y)
            if self.covariance!="classical": raise ValueError("Binomial supports model-based covariance only.")
            def objective(b):
                """Evaluate the binomial objective for the proposed coefficient vector on the fitted
                design.

                Parameters
                ----------
                b : array-like
                    Trial regression coefficients in design-column order.
                """
                eta=_product(Z, b); return np.sum(np.logaddexp(0,eta)-y*eta),_product(Z.T, expit(eta)-y)
            opt=minimize(objective,np.zeros(p),jac=True,method="BFGS",options={"maxiter":self.max_iter,"gtol":1e-7})
            if (not opt.success and np.linalg.norm(opt.jac)>1e-4) or np.max(abs(opt.x))>30: raise RuntimeError("MLE failed or possible separation; use penalized scorecard for prediction.")
            self.params_=opt.x; pr=expit(_product(Z, opt.x)); info=_product(Z.T, Z*(pr*(1-pr))[:,None])
            if np.linalg.cond(info)>1e10: raise RuntimeError("Ill-conditioned information matrix; possible separation.")
            cov=np.linalg.inv(info); ll=-objective(opt.x)[0]; null=np.sum(np.where(y,np.log(y.mean()),np.log1p(-y.mean())))
            df_model=p-int(self.fit_intercept); lr=2*(ll-null) if self.fit_intercept else np.nan
            self.statistics_={"Observations":n,"Residual df":n-p,"Null deviance":-2*null if self.fit_intercept else np.nan,"Residual deviance":-2*ll,"McFadden pseudo R-squared":1-ll/null if self.fit_intercept else np.nan,"Log likelihood":ll,"AIC":2*p-2*ll,"BIC":np.log(n)*p-2*ll,"LR statistic":lr,"LR p-value":stats.chi2.sf(lr,df_model) if df_model>0 and np.isfinite(lr) else np.nan}
            self.residuals_=y-pr; dist=stats.norm; self.notes_=["Unpenalized MLE. Wald intervals are asymptotic; rare events or separation can invalidate inference."]
        else: raise ValueError("Family must be gaussian or binomial.")
        self.cov_=cov; se=np.sqrt(np.diag(cov)); z=self.params_/se; pv=2*dist.sf(abs(z)); q=dist.ppf((1+self.confidence)/2)
        self.coefficients_=pd.DataFrame({"estimate":self.params_,"std_error":se,"statistic":z,"p_value":pv,"CI_lower":self.params_-q*se,"CI_upper":self.params_+q*se,"signif":[significance(v) for v in pv]},index=self.names_)
        if self.family=="binomial":
            self.coefficients_["odds_ratio"]=np.exp(self.params_)
            self.coefficients_["OR_lower"]=np.exp(self.params_-q*se); self.coefficients_["OR_upper"]=np.exp(self.params_+q*se)
        return self
    def predict(self,X):
        """Return fitted Gaussian means or binomial event probabilities in the original row order.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Fitted conditional mean for the Gaussian family or probability of class 1 for the
            binomial family.
        """
        z=_product(self._design(X), self.params_); return expit(z) if self.family=="binomial" else z
    def predict_proba(self,X):
        """Return class-zero and class-one probability columns for a fitted binomial model.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        2D array-like
            Probabilities in class order 0, 1 for the binomial model.
        """
        if self.family!="binomial": raise ValueError("Only binomial has probabilities.")
        p=self.predict(X); return np.c_[1-p,p]
    def summary(self):
        """Return coefficient estimates, standard errors, tests, confidence limits and model
        diagnostics as a StatisticalSummary.

        Returns
        -------
        StatisticalSummary
            Estimates, supporting tables and interpretation notes for console or notebook display.
        """
        return StatisticalSummary(f"{'Logistic regression' if self.family=='binomial' else 'Linear regression'} — {self.covariance}",self.statistics_,{"Coefficients":self.coefficients_,"Residual quantiles":pd.DataFrame({"residual":np.quantile(self.residuals_,[0,.25,.5,.75,1])},index=["Min","Q1","Median","Q3","Max"])},self.notes_+["Significance: *** p<.001; ** p<.01; * p<.05; . p<.10."])
