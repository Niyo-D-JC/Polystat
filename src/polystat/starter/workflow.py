"""Sample eligibility, independent validation blocks and submission contracts."""
from ..progress import track
from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ..benchmarking import validation_folds
from ..common import bh, survival_target
from ..imputation import imputation_grid, _roles
from ..monitoring import covariate_shift


@dataclass
class StarterSplit:
    """Store independent development, calibration and validation blocks with inner fold positions and
    an audit of retained samples.

    Attributes
    ----------
    development : pandas.DataFrame
        Sample used to estimate the model, kept separate from independent validation.
    calibration : pandas.DataFrame
        Held-out rows used for recalibration or uncertainty estimation.
    validation : pandas.DataFrame
        Held-out observations used to evaluate a frozen model.
    cv : list
        Cross-validation settings for the development sample.
    folds : int
        Number of validation splits recorded in the starter plan.
    audit : pandas.DataFrame
        Split sizes and evidence of temporal or group separation.
    """
    development: pd.DataFrame
    calibration: pd.DataFrame
    validation: pd.DataFrame
    cv: list
    folds: int
    audit: pd.DataFrame


def prepare_starter(data, plan, *, scoring=False):
    """Preserve original row IDs. Only apply cohort restrictions to labelled rows.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    scoring : bool, default=False
        Accept a scoring table without requiring unavailable outcomes.

    Returns
    -------
    pandas.DataFrame
        Observations checked against the declared training or scoring roles.
    """
    d = data.copy()
    needed = set(plan.features)
    if plan.id_col:
        needed.add(plan.id_col)
    if scoring and plan.imputation is not None:
        for config in imputation_grid(plan.imputation).values():
            if config is not None:
                needed.update(c for c in _roles(config, plan.time_col, plan.history_col or plan.group_col) if c)
    if not scoring:
        needed.update(plan.outcomes)
        needed.update(c for c in (plan.default_col, plan.closed_col, plan.group_col, plan.domain_col, plan.history_col,
                                  plan.time_col, plan.available_col, plan.segment_col, plan.exposure_col) if c)
    if needed-set(d):
        raise ValueError(f"Champs manquants {sorted(needed-set(d))}.")
    if plan.id_col and (d[plan.id_col].isna().any() or not d[plan.id_col].is_unique):
        raise ValueError("Identifiants absents ou en double. Fournir une clé de ligne unique.")
    if not d.index.is_unique:
        raise ValueError("Index de lignes ambigu.")
    for c in plan.features:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype(float).replace([np.inf, -np.inf], np.nan)
    if scoring:
        return d
    for flag in (plan.default_col, plan.closed_col):
        if flag:
            if not d[flag].isin([0, 1]).all():
                raise ValueError(f"Indicateur binaire complet requis pour {flag}.")
            d = d.loc[d[flag] == 1].copy()
    if plan.exposure_col:
        weight = d[plan.exposure_col].to_numpy(float)
        if not np.isfinite(weight).all() or (weight < 0).any() or not (weight > 0).any():
            raise ValueError("Les expositions de validation doivent être finies et positives ou nulles.")
    for c in (plan.time_col, plan.available_col):
        if c is None:
            continue
        if not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = pd.to_datetime(d[c], errors="raise", utc=True)
        if d[c].isna().any():
            raise ValueError("Une date de découpage ou de disponibilité est manquante.")
    if plan.available_col and (d[plan.available_col] < d[plan.time_col]).any():
        raise ValueError("Date de réalisation antérieure à la date d’observation.")
    for c in (plan.group_col, plan.domain_col):
        if c and d[c].isna().any():
            raise ValueError(f"Clé incomplète {c}.")
    if d.empty or d[plan.outcomes].isna().any().any():
        raise ValueError("Vérifier la population éligible et les cibles manquantes avant modélisation.")
    if plan.task == "survival":
        survival_target(d[plan.outcomes])
    elif plan.task != "exploration":
        y = d[plan.target]
        if plan.task != "multiclass" and not np.isfinite(y.to_numpy(float)).all():
            raise ValueError("Cible numérique non finie.")
        if plan.task == "binary" and set(y.unique()) != {0, 1}:
            raise ValueError("La classification binaire requiert des observations codées 0 et 1.")
        if plan.parameter == "ead" and (y < 0).any():
            raise ValueError("EAD négative.")
        if y.nunique() < 2:
            raise ValueError("Cible constante. Vérifier la période et la définition du résultat.")
    return d


def _partition(d, plan):
    """Return positional indices for three nonempty samples after time, outcome availability, domain
    and entity exclusions.

    Parameters
    ----------
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    """
    ids = np.arange(len(d))
    seed = plan.random_state
    if plan.time_col:
        t = d[plan.time_col]
        dates = np.sort(t.unique())
        size = max(1, len(dates)//5)
        boundary = len(dates)-size
        end = boundary-plan.gap
        start = end-size
        if start-plan.gap < 3:
            raise ValueError("Prévoir au moins cinq dates distinctes et assez d’historique pour l’embargo.")
        a = ids[t.isin(dates[:start-plan.gap])]
        b = ids[t.isin(dates[start:end])]
        c = ids[t.isin(dates[boundary:])]
        if plan.available_col:
            known = d[plan.available_col]
            a = a[(known.iloc[a] < dates[start]).to_numpy()]
            b = b[(known.iloc[b] < dates[boundary]).to_numpy()]
    elif plan.domain_col and d[plan.domain_col].nunique() >= 4:
        domain = d[plan.domain_col]
        levels = np.random.default_rng(seed).permutation(pd.unique(domain))
        c, b = (ids[domain == key] for key in levels[:2])
        a = ids[~domain.isin(levels[:2])]
    elif plan.group_col:
        groups = d[plan.group_col]
        ab, c = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(ids, groups=groups))
        train, cal = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+1)
                          .split(ab, groups=groups.iloc[ab]))
        a, b = ab[train], ab[cal]
    else:
        def strata(ix):
            """Return labels for stratified sampling only when observed class sizes permit a holdout.

            Parameters
            ----------
            ix : array-like
                Candidate row indices for the split.
            """
            if plan.task in ("binary", "multiclass", "survival"):
                labels = d[plan.outcomes[-1]].iloc[ix]
                if labels.value_counts().min() >= 2 and labels.nunique() <= len(ix)//5:
                    return labels
            return None
        ab, c = train_test_split(ids, test_size=.2, random_state=seed, stratify=strata(ids))
        a, b = train_test_split(ab, test_size=.25, random_state=seed+1, stratify=strata(ab))
    if plan.group_col:
        key = d[plan.group_col]
        b = b[~key.iloc[b].isin(key.iloc[c]).to_numpy()]
        a = a[~key.iloc[a].isin(key.iloc[np.r_[b, c]]).to_numpy()]
    if min(len(a), len(b), len(c)) == 0:
        raise ValueError("Un bloc est vide après purge. Revoir les groupes, dates et délais de maturation.")
    return a, b, c


def starter_split(data, plan):
    """Split before profiling. Reserve calibration and final validation outside all candidate folds.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.

    Returns
    -------
    StarterSplit
        Development, calibration and validation samples with the split audit and cross-validation
        settings.
    """
    a, b, c = _partition(data, plan)
    parts = []
    audit = []
    for label, ix in zip(("Développement", "Calibration", "Validation"), (a, b, c)):
        part = data.iloc[np.sort(ix)].copy()
        if plan.time_col:
            part = part.sort_values(plan.time_col, kind="stable")
        row = dict(sample=label, n=len(part))
        if plan.time_col:
            row.update(start=part[plan.time_col].min(), end=part[plan.time_col].max())
        if plan.group_col:
            row["entities"] = part[plan.group_col].nunique()
        if plan.task in ("binary", "survival"):
            row["events"] = int(part[plan.outcomes[-1]].sum())
        if plan.domain_col:
            row["domains"] = part[plan.domain_col].nunique()
        audit.append(row)
        parts.append(part)
    dev = parts[0]
    if plan.exposure_col and parts[2][plan.exposure_col].astype(float).sum() <= 0:
        raise ValueError("Le bloc de validation doit avoir une exposition positive.")
    folds = plan.folds
    if plan.time_col:
        folds = min(folds, dev[plan.time_col].nunique()-1)
    if plan.group_col:
        folds = min(folds, dev[plan.group_col].nunique())
    strata = dev[plan.outcomes[-1]].to_numpy() if plan.task != "regression" else None
    if not plan.time_col and not plan.group_col and not plan.domain_col and strata is not None:
        folds = min(folds, int(pd.Series(strata).value_counts().min()))
    if plan.task in ("binary", "multiclass") and set(dev[plan.target]) != set(data[plan.target]):
        raise ValueError("Une classe est absente du développement. Étendre l’historique.")
    if folds < 2:
        raise ValueError("Support insuffisant pour deux plis indépendants.")
    cv = validation_folds(dev, folds=folds, time_col=plan.time_col, group_col=plan.group_col,
                          available_col=plan.available_col, domain_col=plan.domain_col,
                          gap=plan.gap, stratify=strata, random_state=plan.random_state)
    for fold in cv:
        train = dev.iloc[fold.train]
        from ..leakage import leakage_audit
        for outcome in plan.outcomes:
            proxies = leakage_audit(train[plan.features], train[outcome])
            if proxies.blocked.any():
                fields = ", ".join(proxies.index[proxies.blocked])
                raise ValueError(f"Copie de la cible ou information future dans {fields}. Vérifier la provenance.")
        if plan.task in ("binary", "multiclass") and set(train[plan.target]) != set(dev[plan.target]):
            raise ValueError(f"Classe absente du pli {fold.name}. Revoir les dates ou les effectifs.")
        if plan.task == "survival" and not train[plan.outcomes[1]].sum():
            raise ValueError(f"Aucun événement dans le pli {fold.name}.")
    return StarterSplit(*parts, cv, folds, pd.DataFrame(audit))


def stability_audit(split, plan, *, max_psi=None, max_missing_change=None):
    """Out-of-fold shift, association sign changes and multiplicity-adjusted tests.

    Parameters
    ----------
    split : StarterSplit
        Aligned development, calibration and validation samples.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    max_psi : float, optional
        Review threshold on the population stability index relative to development.
    max_missing_change : float, optional
        Maximum absolute change in the missing fraction. A value of 0.05 allows five percentage
        points.

    Returns
    -------
    tuple
        Predictor summary ordered by worst PSI and the underlying population-specific diagnostics.
    """
    max_psi = plan.max_psi if max_psi is None else max_psi
    max_missing_change = plan.max_missing_change if max_missing_change is None else max_missing_change
    if not np.isfinite([max_psi, max_missing_change]).all() or min(max_psi, max_missing_change) < 0:
        raise ValueError("Tolérances de stabilité invalides.")
    data, rows = split.development, []
    for fold in track(split.cv, "Stabilité inter-plis"):
        ref, hold = data.iloc[fold.train], data.iloc[fold.test]
        tab = covariate_shift(ref, hold, columns=plan.features)
        tab["fold"] = fold.name
        tab["missing_change"] = tab.target_missing-tab.reference_missing
        for label, part in (("train", ref), ("test", hold)):
            association = {}
            if plan.task in ("binary", "regression"):
                for col in plan.features:
                    if not pd.api.types.is_numeric_dtype(part[col]):
                        continue
                    v = part[[col, plan.target]].dropna()
                    if len(v) >= 5 and v.nunique().min() > 1:
                        association[col] = stats.spearmanr(v[col], v[plan.target]).statistic
            tab["rho_"+label] = tab.feature.map(association).astype(float)
        rows.append(tab)
    detail = pd.concat(rows, ignore_index=True)
    detail["q_value"] = bh(detail.p_value)
    detail["sign_reversal"] = detail.rho_train*detail.rho_test < 0
    detail["testable_sign"] = detail.rho_train.notna() & detail.rho_test.notna()
    detail["review"] = (detail.psi > max_psi) | (detail.missing_change.abs() > max_missing_change)
    summary = detail.groupby("feature").agg(
        n_folds=("fold", "size"), worst_psi=("psi", "max"), median_psi=("psi", "median"),
        max_missing_change=("missing_change", lambda s: s.abs().max()), unseen=("unseen", "max"),
        sign_checks=("testable_sign", "sum"), reversals=("sign_reversal", "sum"),
        alerts=("review", "sum"))
    return summary.sort_values("worst_psi", ascending=False), detail


def submission_frame(ids, scores, *, id_col="id", prediction_col="prediction", template=None,
                     labels=None, class_columns=None):
    """Validate keys, dimensions and probability columns. Match the exact template order.

    Parameters
    ----------
    ids : array-like
        Row identifiers paired with predictions before any submission reordering.
    scores : array-like
        Model outputs in the order of the corresponding observations.
    id_col : str, default='id'
        Unique observation or entity key used to align records across tables.
    prediction_col : str, default='prediction'
        Destination field for one prediction or risk score.
    template : pandas.DataFrame, optional
        Required submission layout. Match identifiers before assigning prediction values.
    labels : sequence, optional
        Fitted class labels in prediction-column order.
    class_columns : mapping, optional
        Submission column name for each class label.

    Returns
    -------
    pandas.DataFrame
        Predictions matched to the expected identifiers, column names and row order.
    """
    keys = pd.Index(ids, name=id_col)
    values = np.asarray(scores, float)
    if (keys.empty or keys.hasnans or not keys.is_unique or values.ndim not in (1, 2)
            or len(keys) != len(values) or not np.isfinite(values).all()):
        raise ValueError("Une prévision finie par clé unique est requise.")
    if values.ndim == 1:
        names = [prediction_col]
    else:
        if labels is None or len(labels) != values.shape[1] or ((values < 0) | (values > 1)).any() or not np.allclose(
                values.sum(axis=1), 1., rtol=0., atol=1e-7):
            raise ValueError("Distribution multiclasse invalide.")
        if class_columns is None:
            names = list(map(str, labels))
        else:
            if set(class_columns) != set(labels):
                raise ValueError("Associer explicitement chaque classe à une colonne.")
            names = [class_columns[k] for k in labels]
    if len(set(names)) != len(names) or id_col in names or not all(isinstance(s, str) and s for s in [id_col, *names]):
        raise ValueError("Noms de colonnes ambigus.")
    result = pd.DataFrame(values.reshape(len(keys), -1), columns=names)
    result.insert(0, id_col, keys.to_numpy())
    if template is not None:
        if (not template.columns.is_unique or set(template) != set(result)
                or len(template) != len(keys) or template[id_col].isna().any()):
            raise ValueError("Schéma ou effectif différent du modèle de soumission.")
        order = pd.Index(template[id_col].astype(str))
        source = pd.Index(keys.astype(str))
        if not order.is_unique or not source.is_unique or not order.isin(source).all():
            raise ValueError("Les identifiants doivent correspondre exactement au modèle de soumission.")
        result = result.iloc[source.get_indexer(order)][list(template)].reset_index(drop=True)
        result[id_col] = template[id_col].to_numpy()
    return result


def write_submission(frame, path):
    """Write a complete CSV atomically after checking the prediction contract.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    path : str or Path
        Local file location, resolved from the working directory when relative.

    Returns
    -------
    str or Path
        Destination of the validated submission CSV.
    """
    out = Path(path)
    if out.suffix.lower() != ".csv" or frame.empty or frame.isna().any().any():
        raise ValueError("Soumission CSV complète attendue.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp, index=False, encoding="utf-8")
        os.replace(temp, out)
    finally:
        temp.unlink(missing_ok=True)
    return out
