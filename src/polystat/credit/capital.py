"""Credit risk capital calculations. All risk weights, PDs and LGDs are decimals."""
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .exposure import _inputs, _nonnegative


def standardized_rwa(ead, risk_weight):
    """Apply externally determined standardised risk weights to net credit exposure.

    Parameters
    ----------
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.
    risk_weight : float or array-like
        Applicable standardized risk weight as a multiplier, so 1.5 means 150%.

    Returns
    -------
    pandas.DataFrame
        Exposure, risk weight and risk-weighted amount per position. RWA equals exposure times the
        weight.
    """
    index, (balance, rw) = _inputs(ead, risk_weight)
    _nonnegative(balance, rw)
    return pd.DataFrame({"ead": np.atleast_1d(balance), "risk_weight": np.atleast_1d(rw),
                         "rwa": np.atleast_1d(balance * rw)}, index=index)


def irb_rwa(pd_value, lgd, ead, *, asset_class="corporate", maturity=2.5,
            sales_millions=None, financial_multiplier=False, pd_floor=0., lgd_floor=0.,
            defaulted=False, elbe=None):
    """Basel CRE31 risk weight functions with explicitly supplied parameter floors.

    Classes: corporate, bank, sovereign, mortgage, revolving (qualifying), retail
    (other). Turnover in EUR millions applies only to corporate firms. For defaulted
    exposures, provide ELBE as a fraction of EAD. K = max(LGD - ELBE, 0).

    Parameters
    ----------
    pd_value : float or array-like
        Probability of default as a fraction between 0 and 1.
    lgd : float or array-like
        Loss per unit of exposure conditional on default, in decimal form.
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.
    asset_class : str or sequence, default='corporate'
        Use corporate, bank, sovereign, mortgage, revolving or retail, either as a common class or
        one class per exposure.
    maturity : float or array-like, default=2.5
        Effective wholesale maturity in years, positive and at most five.
    sales_millions : float or array-like, optional
        Annual sales in millions for the size adjustment. Omit for an unadjusted corporate.
    financial_multiplier : bool or array-like, default=False
        Apply the eligible financial-institution correlation multiplier.
    pd_floor : float or array-like, default=0.0
        Lower bound on the corresponding risk parameter, expressed as a fraction.
    lgd_floor : float or array-like, default=0.0
        Lower bound on the corresponding risk parameter, expressed as a fraction.
    defaulted : bool or array-like, default=False
        Indicator of existing default at the assessment date.
    elbe : float or array-like, optional
        Best estimate of expected loss per unit of exposure for defaulted positions.

    Returns
    -------
    pandas.DataFrame
        Per-position effective inputs, risk parameters and risk-weighted assets. Use the calculation
        assumptions and retain the exposure currency.

    Notes
    -----
    The output uses k for the capital fraction, capital for k multiplied by EAD, and rwa for 12.5
    times capital. For an already defaulted exposure the implementation uses the positive part of
    LGD minus ELBE. The selected asset class, floors and eligibility flags are supplied assumptions
    and require separate review.
    """
    classes = ("corporate", "bank", "sovereign", "mortgage", "revolving", "retail")
    codes = {label: code for code, label in enumerate(classes)}
    if isinstance(asset_class, str):
        labels = codes.get(asset_class, -1)
    else:
        labels = pd.Series(asset_class).map(codes)
        if not isinstance(asset_class, pd.Series):
            labels = labels.to_numpy()
    values = (pd_value, lgd, ead, maturity, 50. if sales_millions is None else sales_millions,
              financial_multiplier, pd_floor, lgd_floor, defaulted, 0. if elbe is None else elbe, labels)
    index, arrays = _inputs(*values)
    p, loss, balance, m, sales, multiplier, pf, lf, bad, best, code = map(np.atleast_1d, arrays)
    if not np.isin(code, range(len(classes))).all():
        raise ValueError(f"Unknown asset class. Use one of {classes}.")
    if not np.isin([multiplier, bad], [0, 1]).all():
        raise ValueError("Binary default and financial multiplier flags required.")
    _nonnegative(loss, balance, sales, pf, lf, best)
    default = bad.astype(bool)
    if default.any() and elbe is None:
        raise ValueError("ELBE required for defaulted exposures.")
    wholesale = code <= 2
    if ((multiplier == 1) & ~np.isin(code, [0, 1])).any():
        raise ValueError("Correlation multiplier reserved for eligible financial institutions.")
    if ((code == 0) & (sales < 50) & (multiplier == 1)).any():
        raise ValueError("Cannot combine SME and financial institution adjustments.")
    if ((m <= 0) | (m > 5))[wholesale & ~default].any():
        raise ValueError("Provide effective wholesale maturity in (0, 5] years.")
    if ((p < 0) | (p > 1) | (pf >= 1)).any():
        raise ValueError("Invalid PD or PD floor.")
    used_p = np.where(default, 1., np.maximum(p, pf))
    used_lgd = np.maximum(loss, lf)
    if ((used_p <= 0) | (used_p >= 1))[~default].any():
        raise ValueError("Performing PD must be inside (0,1) after floors.")

    # Use benign interior values outside the relevant formula's domain.
    q = np.where(default, .01, used_p)
    common = -np.expm1(-50*q) / -np.expm1(-50.)
    retail = -np.expm1(-35*q) / -np.expm1(-35.)
    corr = np.select([wholesale, code == 3, code == 4],
                     [.24 - .12*common, .15, .04], default=.16 - .13*retail)
    size = .04 * (50 - np.clip(sales, 5, 50)) / 45
    corr = (corr - np.where(code == 0, size, 0.)) * (1 + .25*multiplier)
    b = np.where(wholesale & ~default, (.11852 - .05478*np.log(q))**2, 0.)
    if (1 - 1.5*b <= 0).any():
        raise ValueError("PD too small for a valid maturity adjustment. Check applicable floors.")
    adjustment = (1 + (m - 2.5)*b) / (1 - 1.5*b)
    conditional = ndtr((ndtri(q) + np.sqrt(corr)*ndtri(.999)) / np.sqrt(1 - corr))
    k = np.where(default, np.maximum(used_lgd - best, 0.),
                 np.maximum(used_lgd * (conditional - q) * adjustment, 0.))
    return pd.DataFrame({
        "asset_class": np.array(classes)[code.astype(int)], "defaulted": default,
        "pd": used_p, "lgd": used_lgd, "ead": balance, "correlation": np.where(default, np.nan, corr),
        "maturity_adjustment": np.where(default, np.nan, adjustment),
        "el": np.where(default, best, used_p * used_lgd) * balance,
        "k": k, "risk_weight": 12.5*k, "rwa": 12.5*k*balance, "capital": k*balance,
    }, index=index)


def capital_summary(model_rwa, standard_rwa, *, floor_ratio, capital_ratio=.08):
    """Apply a user-specified output floor once to comparable aggregate RWA totals.

    Parameters
    ----------
    model_rwa : array-like
        Position-level risk-weighted amounts from the named approach in a common currency.
    standard_rwa : array-like
        Position-level risk-weighted amounts from the named approach in a common currency.
    floor_ratio : float
        Fraction of standardized RWA setting the aggregate lower bound.
    capital_ratio : float, default=0.08
        Capital requirement per unit of final RWA, expressed as a decimal.

    Returns
    -------
    pandas.Series
        Aggregate model, standardized and floor-adjusted measures with capital implied by the
        supplied capital ratio.
    """
    model = np.asarray(model_rwa, float)
    standard = np.asarray(standard_rwa, float)
    for amounts in (model, standard):
        if (amounts.ndim > 1 or amounts.size == 0 or not np.isfinite(amounts).all()
                or (amounts < 0).any()):
            raise ValueError("Invalid RWA amounts.")
    if not 0 <= floor_ratio <= 1 or not 0 <= capital_ratio <= 1:
        raise ValueError("Invalid floor or capital ratio.")
    floor = standard.sum() * floor_ratio
    used = max(model.sum(), floor)
    return pd.Series({"model_rwa": model.sum(), "standard_rwa": standard.sum(),
                      "floor_rwa": floor, "floor_addon": used - model.sum(),
                      "rwa": used, "capital": used * capital_ratio})
