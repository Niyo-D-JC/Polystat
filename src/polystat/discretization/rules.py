"""Training-only construction of numeric intervals and categorical membership maps."""
import hashlib
import math
import numbers

import numpy as np
import pandas as pd

from .splits import METHODS, UNSUPERVISED, boundaries


def scalar(value):
    """Normalize scalar category codes for exact JSON round trips, rejecting nonfinite codes.

    Parameters
    ----------
    value : object
        Scalar to convert to a JSON-compatible value.

    Returns
    -------
    object
        Scalar representation suitable for recording the fitted rule.
    """
    if isinstance(value,np.generic):
        value = value.item()
    if not isinstance(value,(bool,int,float,str)) or isinstance(value,float) and not math.isfinite(value):
        raise ValueError("Utiliser des modalités de type texte, booléen ou nombre fini.")
    return value


def fingerprint(values, y):
    """Identify the ordered training pairs for a manual edit without retaining the individual data.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.

    Returns
    -------
    str
        Digest of the ordered training values and outcomes used to guard manual partition edits.
    """
    frame = pd.DataFrame({"value":values.to_numpy(),"response":y})
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()


def vector(values, index, name):
    """Validate a one-dimensional array, enforcing alignment of indexed inputs.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    index : pandas.Index
        Row labels used to align values and restore the output order.
    name : str
        Human-readable identifier used in tables and diagnostic messages.

    Returns
    -------
    pandas.Series
        Values aligned to the requested row index.
    """
    if isinstance(values,pd.Series) and not values.index.equals(index):
        raise ValueError(f"{name} doit suivre l’index des prédicteurs.")
    data = np.asarray(values)
    if data.shape != (len(index),) or pd.isna(data).any():
        raise ValueError(f"{name} doit être un vecteur complet de même longueur que X.")
    return data


def response(values, index, target, fitting=False):
    """Check outcome type and support for binary defaults, rates and amounts.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    index : pandas.Index
        Row labels used to align values and restore the output order.
    target : str
        Response family, one of pd, binary, lgd, ccf, ead or continuous.
    fitting : bool, default=False
        True while learning the transformation, false when reusing the fitted rules.

    Returns
    -------
    array-like
        Outcomes after checking the support required by the selected target.
    """
    a = vector(values,index,"La cible").astype(float)
    if not np.isfinite(a).all() or target == "ead" and (a < 0).any():
        raise ValueError("Cible non finie ou montant EAD négatif.")
    if target in ("binary","pd") and (not np.isin(a,[0,1]).all() or fitting and np.ptp(a) == 0):
        raise ValueError("La PD nécessite une cible 0/1 avec les deux classes à l’apprentissage.")
    return a


def _check(cfg, has_y):
    """Reject ambiguous methods, roles and constraint values before fitting one variable.

    Parameters
    ----------
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    has_y : bool
        Whether outcomes are available to learn supervised thresholds.
    """
    method = cfg["method"]
    if method not in METHODS:
        raise ValueError(f"Méthode inconnue. Utiliser {sorted(METHODS)}.")
    if not has_y and (method not in UNSUPERVISED or cfg["monotonic"] is not None or cfg["min_gap"]
                      or cfg["min_events"] or cfg["min_non_events"]):
        raise ValueError("Cette méthode ou contrainte exige la cible d’apprentissage.")
    if not cfg["binary"] and (method in ("chimerge","mdlp") or cfg["min_events"] or cfg["min_non_events"]):
        raise ValueError("ChiMerge, MDLP et les minima de défauts sont réservés aux cibles binaires.")
    if cfg["monotonic"] not in (None,"auto","increasing","decreasing"):
        raise ValueError("Monotonie attendue parmi None, auto, increasing, decreasing.")
    allowed = ("gini","entropy","log_loss") if cfg["binary"] else ("variance","squared_error")
    if cfg["criterion"] is not None and cfg["criterion"] not in allowed:
        raise ValueError(f"Critère incompatible avec la cible. Choisir {allowed}.")
    if cfg["test"] not in ("mannwhitney","ks"):
        raise ValueError("Choisir mannwhitney ou ks pour la comparaison des cibles continues.")
    for key in ("min_events","min_non_events","max_bins","prebins","permutations"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key.startswith("min_") else 1):
            raise ValueError(f"Entier incorrect pour {key}.")
    if (cfg["prebins"] < 2 or not 0 < cfg["alpha"] < 1 or not 0 <= cfg["rare_fraction"] <= 1
            or not np.isfinite(cfg["min_gap"]) or cfg["min_gap"] < 0):
        raise ValueError("Vérifier préclasses, seuil, fréquence rare et écart minimal.")
    size = cfg["min_size"]
    if (isinstance(size,bool) or not isinstance(size,numbers.Real) or not np.isfinite(size)
            or size < 0 or size > 1 and not float(size).is_integer()):
        raise ValueError("min_size doit être une proportion ou un nombre entier de lignes.")


def _members(values, y, cfg, expert):
    """Pre-pool rare categories and order remaining groups without splitting a modality.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    expert : bool
        Use the explicit category groups provided by the analyst.
    """
    observed = [scalar(v) for v in pd.unique(values)]
    rare = []
    if expert is not None:
        groups = [[scalar(v) for v in group] for group in expert]
        flat = [v for group in groups for v in group]
        if len(flat) != len(set(flat)) or set(flat) != set(observed) or not all(groups):
            raise ValueError("Les groupes experts doivent couvrir les modalités observées exactement une fois.")
    else:
        counts = pd.Series(values).value_counts()
        rare = [v for v in observed if counts[v] < len(values)*cfg["rare_fraction"]]
        rare_set = set(rare)
        groups = [[v] for v in observed if v not in rare_set]
        if rare:
            groups.append(rare)
        if cfg["method"] not in UNSUPERVISED:
            means = pd.Series(y).groupby(values,sort=False).mean()
            def key(group):
                """Order pooled levels by their training mean with a deterministic tie break.

                Parameters
                ----------
                group : sequence
                    Modalities assigned to one common bin.
                """
                score = np.average([means[v] for v in group],weights=[counts[v] for v in group])
                return (-score if cfg["monotonic"] == "decreasing" else score,repr(group))
            groups.sort(key=key)
        else:
            groups.sort(key=lambda g:(-sum(counts[v] for v in g),repr(g)))
    mapping = {v:i for i,g in enumerate(groups) for v in g}
    return groups, rare, np.asarray([mapping[v] for v in values],float)


def _ordinary(values, spec):
    """Separate predefined exceptional values and missing data before numeric conversion.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    spec : mapping
        Frozen boundaries, group labels and training statistics for one variable.
    """
    result = np.full(len(values),"MISSING",object)
    regular = values.notna().to_numpy(copy=True)
    for i, value in enumerate(spec["special"],1):
        mask = values.eq(value).fillna(False).to_numpy(bool)
        result[mask] = f"SPECIAL_{i:02d}"
        regular &= ~mask
    return result, regular


def assign(values, spec):
    """Apply a frozen map without consulting any response or learning new levels.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    spec : mapping
        Frozen boundaries, group labels and training statistics for one variable.

    Returns
    -------
    array-like
        Assigned class codes, including the reserved exceptional groups.
    """
    result, regular = _ordinary(values,spec)
    if spec["categorical"]:
        lookup = {v:spec["labels"][i] for i,group in enumerate(spec["groups"]) for v in group}
        result[regular] = [lookup.get(v,"UNKNOWN") for v in values.to_numpy()[regular]]
    else:
        x = pd.to_numeric(values[regular],errors="raise").to_numpy(float)
        if np.isnan(x).any():
            raise ValueError("Valeur numérique ambiguë.")
        result[regular] = np.asarray(spec["labels"],object)[np.searchsorted(spec["cuts"],x,side="right")]
    return result


def choose_reference(spec, choice):
    """Resolve an explicit class, an anchor value or an extremum over supported ordinary bins.

    Parameters
    ----------
    spec : mapping
        Frozen boundaries, group labels and training statistics for one variable.
    choice : str or mapping
        Requested reference mode, explicit bin code or selector containing a raw value.

    Returns
    -------
    scalar
        Unique group identifier defining the baseline for subsequent contrasts.
    """
    if isinstance(choice,dict) and set(choice) == {"value"}:
        choice = assign(pd.Series([choice["value"]]),spec)[0]
    supported = [i for i,n in enumerate(spec["counts"]) if n]
    candidates = [i for i in supported if spec["labels"][i].startswith("B")] or supported
    if choice in ("auto","lowest","highest","first"):
        if choice == "auto":
            choice = "first" if spec["means"][candidates[0]] is None else "lowest"
        if choice == "first":
            return spec["labels"][candidates[0]]
        if spec["means"][candidates[0]] is None:
            raise ValueError("Le choix par niveau de risque nécessite une cible.")
        sign = -1 if choice == "highest" else 1
        i = min(candidates,key=lambda j:(sign*spec["means"][j],-spec["counts"][j],j))
        return spec["labels"][i]
    if choice not in [spec["labels"][i] for i in supported]:
        raise ValueError("Référence absente ou sans observation. Donner un code de classe observé.")
    return choice


def learn(values, y, cfg, binary, smoothing, seed, choice):
    """Build one frozen rule and its sufficient summary statistics from aligned training pairs.

    Parameters
    ----------
    values : array-like
        Raw values in observation order, including missing and special codes.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    smoothing : float
        Pseudo-count added to avoid unstable estimates in sparse cells.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    choice : str or mapping
        Requested reference mode, explicit bin code or selector containing a raw value.

    Returns
    -------
    mapping
        Complete partition specification with training support, labels and reference.
    """
    cfg = dict(cfg,binary=binary,seed=seed)
    _check(cfg,y is not None)
    categorical = cfg["categorical"]
    if categorical is None:
        categorical = not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
    cfg["categorical"] = categorical
    special = [scalar(v) for v in cfg["special_values"]]
    if len(set(special)) != len(special):
        raise ValueError("Valeurs spéciales en double.")
    locks = sorted(float(v) for v in cfg["fixed_splits"])
    if len(set(locks)) != len(locks) or not np.isfinite(locks).all():
        raise ValueError("Seuils imposés non finis ou dupliqués.")
    if categorical and (locks or cfg["cuts"] is not None) or not categorical and cfg["groups"] is not None:
        raise ValueError("Utiliser cuts pour les mesures et groups pour les modalités.")
    if cfg["method"] == "expert":
        if categorical and cfg["groups"] is None or not categorical and cfg["cuts"] is None:
            raise ValueError("Préciser les seuils ou groupes experts.")
    elif cfg["cuts"] is not None or cfg["groups"] is not None:
        raise ValueError("Utiliser method='expert' ou fixed_splits pour des coupures hybrides.")
    spec = dict(categorical=bool(categorical), special=special, fixed=locks, smoothing=smoothing,
                method=cfg["method"], test=cfg["test"], signature=fingerprint(values,y),
                groups=[],rare=[],cuts=[],direction=None,status="empty")
    _, mask = _ordinary(values,spec)
    target = np.zeros(len(values)) if y is None else y
    z = target[mask]
    size = cfg["min_size"]
    cfg["minimum"] = max(1,math.ceil(size*len(values)) if isinstance(size,float) and size <= 1 else int(size))
    if cfg["method"] == "expert" and not categorical:
        cuts = [float(v) for v in cfg["cuts"]]
        if cuts != sorted(set(cuts)) or not np.isfinite(cuts).all() or not set(locks).issubset(cuts):
            raise ValueError("Les seuils doivent être finis, croissants, uniques et inclure tous les seuils imposés.")
        locks = cuts
    if len(z):
        if categorical:
            groups, spec["rare"], x = _members(values.to_numpy()[mask], z, cfg, cfg["groups"])
            if cfg["method"] == "expert":
                locks = list(range(1,len(groups)))
        else:
            x = pd.to_numeric(values[mask],errors="raise").to_numpy(float)
            if not np.isfinite(x).all():
                raise ValueError("Nettoyer les infinis de l’apprentissage avant de calculer les coupures.")
        cuts,direction,status = boundaries(x,z,cfg,locks,categorical)
        spec.update(direction=direction,status=status)
        if categorical:
            packed = [[] for _ in range(len(cuts)+1)]
            for j,group in enumerate(groups):
                packed[np.searchsorted(cuts,j,side="right")].extend(group)
            spec["groups"] = packed
        else:
            spec["cuts"] = cuts
    elif locks or cfg["groups"] is not None or cfg["min_events"] or cfg["min_non_events"]:
        raise ValueError("Aucune observation ordinaire pour ces contraintes.")
    n_bins = len(spec["groups"]) if categorical else len(spec["cuts"])+1
    spec["labels"] = ([f"B{i+1:02d}" for i in range(n_bins)]
        + [f"SPECIAL_{i+1:02d}" for i in range(len(special))]+["MISSING"]+(["UNKNOWN"] if categorical else []))
    labels = assign(values,spec)
    counts, totals = [], []
    for label in spec["labels"]:
        rows = labels == label
        counts.append(int(rows.sum()))
        totals.append(float(target[rows].sum()))
    spec["counts"] = counts
    spec["events"] = list(map(int,totals)) if binary and y is not None else None
    spec["means"] = [s/n if y is not None and n else None for s,n in zip(totals,counts)]
    spec["reference"] = choose_reference(spec,choice)
    return spec
