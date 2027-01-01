"""Input roles, independent splits, row identity and outputs for task-specific studies."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ..features import RobustPreprocessor
from ..imputation import imputation_grid, make_imputer, compare_imputations
from ..monitoring import covariate_shift
from .catalog import TASKS


@dataclass
class TaskResult:
    """A primary result table indexed by row or entity, metrics, supporting tables and fitted objects.

    Tables preserve natural units such as edges, periods or actions. Only row-indexed
    predictions accept a competition template. Fitted objects remain in memory.

    Attributes
    ----------
    output : pandas.DataFrame
        Predictions or derived quantities indexed by their observation or entity keys.
    metrics : dict
        Named performance measures and their estimated values.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    fitted : dict
        Trained estimators and transformations available for inspection.
    """
    output: pd.DataFrame
    metrics: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    fitted: dict = field(default_factory=dict)

    def submission(self, *, id_col=None, prediction_col=None, template=None, columns=None):
        """Place the chosen output fields beside their key and align exactly to an optional template.

        For a single requested score, prediction_col renames the first field.
        With columns supplied explicitly, their order controls the export.
        Reject duplicate keys, partial matches, missing or infinite predictions.

        Parameters
        ----------
        id_col : str, optional
            Unique observation or entity key used to align records across tables.
        prediction_col : str, optional
            Destination field for one prediction or risk score.
        template : pandas.DataFrame, optional
            Required submission layout. Match identifiers before assigning prediction values.
        columns : sequence of str, optional
            Names of the variables to use, in design order.

        Returns
        -------
        pandas.DataFrame
            Row-level output aligned to the supplied identifier and submission schema.
        """
        frame = self.output if columns is None else self.output[list(columns)]
        key = id_col or frame.index.name or "id"
        if prediction_col is not None:
            frame = frame.iloc[:, :1].set_axis([prediction_col], axis=1)
        if (key in frame or not frame.columns.is_unique or frame.index.hasnans or not frame.index.is_unique
                or frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all()):
            raise ValueError("Clé ou résultats ambigus, absents ou non finis.")
        out = frame.rename_axis(key).reset_index()
        if template is not None:
            if (not template.columns.is_unique or set(template) != set(out) or len(template) != len(out)
                    or template[key].isna().any()):
                raise ValueError("Colonnes ou taille du gabarit incompatibles.")
            old, new = pd.Index(out[key].astype(str)), pd.Index(template[key].astype(str))
            if not old.is_unique or not new.is_unique or not new.isin(old).all():
                raise ValueError("Clés du gabarit incompatibles.")
            out = out.iloc[old.get_indexer(new)][list(template)].reset_index(drop=True)
            out[key] = template[key].to_numpy()
        return out

    def plot(self):
        """Build a bounded Plotly preview of an image, time series or primary result distribution.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure ready for notebook display or export as HTML.
        """
        import plotly.graph_objects as go
        if "image" in self.tables:
            fig = go.Figure(go.Heatmap(z=self.tables["image"].to_numpy(), colorscale="Viridis"))
            fig.update_yaxes(autorange="reversed", scaleanchor="x")
        elif "history" in self.tables:
            z = self.tables["history"]
            fig = go.Figure(go.Scatter(x=z.index, y=z.observed, name="Historique"))
            for date in z.index[z.break_signal]:
                fig.add_vline(x=date, line_dash="dot")
        else:
            d = self.output.head(2500)
            numeric = d.select_dtypes("number")
            if len(numeric.columns) >= 2:
                fig = go.Figure(go.Scattergl(x=numeric.iloc[:, 0], y=numeric.iloc[:, 1], mode="markers"))
                fig.update_layout(xaxis_title=str(numeric.columns[0]), yaxis_title=str(numeric.columns[1]))
            else:
                col = numeric.columns[0] if len(numeric.columns) else d.columns[0]
                fig = go.Figure(go.Histogram(x=d[col].astype(str).str.len() if col == "text" else d[col]))
                fig.update_xaxes(title="Longueur du texte" if col == "text" else str(col))
        return fig.update_layout(template="plotly_white", height=380)


def configure(frame, plan, options):
    """Check declared roles, label cardinality and allowed options before writing any notebook.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    options : dict
        Additional role definitions and task-specific settings.

    Returns
    -------
    object
        Predictor fields remaining after checking task-specific roles and options.
    """
    spec = TASKS[plan.task]
    roles = set(spec.roles.split())
    known = {"target", "time_col", "group_col"}
    unknown = set(options)-set(spec.options.split())-(roles-known)
    if unknown:
        raise ValueError(f"Options inconnues pour {plan.task} {sorted(unknown)}.")
    fields = [options.get(k) for k in roles-known]
    if "capacity_col" in options:
        fields.append(options["capacity_col"])
    if any(not isinstance(c, str) or c not in frame for c in fields):
        raise ValueError(f"Rôles à renseigner pour {plan.task} {spec.roles}.")
    if any(not getattr(plan, k) for k in roles & known):
        raise ValueError(f"Rôles requis pour {plan.task} {spec.roles}.")
    if plan.task == "multilabel":
        if len(plan.outcomes) < 2:
            raise ValueError("Renseigner au moins deux cibles binaires.")
    elif len(plan.outcomes) != int("target" in roles):
        raise ValueError("Vérifier le nombre de cibles requis pour cette tâche.")
    if plan.task == "ordinal" and "order" not in options:
        raise ValueError("Préciser order du niveau le plus faible au plus élevé.")
    if plan.task == "optimization" and "budget" not in options:
        raise ValueError("Préciser le budget total.")
    if set(plan.outcomes)-set(frame):
        raise ValueError("Vérifier les noms des cibles dans la table fournie.")
    if plan.task == "ordinal":
        order = options["order"]
        if not isinstance(order, (list, tuple)) or len(order) != len(set(order)) or set(order) != set(frame[plan.target]):
            raise ValueError("L’ordre doit couvrir chaque niveau observé exactement une fois.")
    if plan.exposure_col and plan.task != "count":
        raise ValueError("L’exposition est réservée au modèle de comptage.")
    plan.task_options = options
    return fields


def partition(d, plan, *, calibration=False):
    """Reserve a final block and optionally a separate calibration block without sharing entities.

    Chronological partitions operate on distinct timestamps. For sequence and
    ranking, the unit of validation is an entire group, not a row.

    Parameters
    ----------
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    calibration : bool, default=False
        Reserve a separate block for calibrating the predictive intervals.

    Returns
    -------
    tuple
        Training and evaluation subsets with a calibration subset when required.
    """
    grouped = plan.task in ("ranking", "sequence")
    def split(frame, fraction, seed):
        """Split one block using chronological, grouped or random holdout in that priority order.

        Parameters
        ----------
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        fraction : float
            Share of records allocated to the held-out sample.
        seed : int
            Seed for reproducible random draws with unchanged data and settings.
        """
        if plan.time_col and not grouped:
            t = frame[plan.time_col]
            dates = np.sort(t.unique())
            i = len(dates)-max(1, int(np.ceil(fraction*len(dates))))
            if i-plan.gap < 1:
                raise ValueError("Historique insuffisant pour la séparation temporelle.")
            a = frame.loc[t.isin(dates[:i-plan.gap])]
            b = frame.loc[t.isin(dates[i:])]
            if plan.available_col:
                a = a.loc[a[plan.available_col] < dates[i]]
            if plan.group_col:
                a = a.loc[~a[plan.group_col].isin(b[plan.group_col])]
        elif plan.group_col:
            i, j = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
                        .split(frame, groups=frame[plan.group_col]))
            a, b = frame.iloc[i], frame.iloc[j]
        else:
            strata = None
            if plan.task == "ordinal":
                counts = frame[plan.target].value_counts()
                if counts.min() >= 2 and len(counts) <= len(frame)*fraction:
                    strata = frame[plan.target]
            a, b = train_test_split(frame, test_size=fraction, stratify=strata, random_state=seed)
        if min(len(a), len(b)) < 1:
            raise ValueError("Séparation vide après purge.")
        return a.sort_index(), b.sort_index()
    train, valid = split(d, .2, plan.random_state)
    if calibration:
        train, cal = split(train, .25, plan.random_state+1)
        return train, cal, valid
    return train, valid


class Study:
    """Hold input data and configuration for one analysis without modifying the caller's frames.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    test : pandas.DataFrame
        Separate observations reserved for evaluation or scoring.
    """
    def __init__(self, data, plan, test):
        """Check identifiers, required scoring fields and model inputs, including timing and exposure.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        plan : StarterPlan
            Declared column roles, task settings and validation rules inferred or supplied before
            execution.
        test : pandas.DataFrame
            Separate observations reserved for evaluation or scoring.
        """
        self.plan, self.options, self.seed = plan, plan.task_options, plan.random_state
        self.d, self.test = data.copy(), None if test is None else test.copy()
        self.cols, self.y = plan.features, plan.target
        self.tables = {}
        self.fitted = {}
        if test is not None and not TASKS[plan.task].row and plan.task != "time_series":
            raise ValueError("Ce parcours produit des résultats par entité ou par scénario sans jeu test.")
        for frame in (self.d, self.test):
            if frame is None:
                continue
            keys = [plan.id_col if frame is self.d or plan.task != "time_series" else None, plan.exposure_col]
            if frame is self.d or plan.task in ("ranking", "sequence"):
                keys.append(plan.group_col)
            if frame is self.d or plan.task in ("sequence", "time_series"):
                keys.append(plan.time_col)
            if frame is self.d:
                keys.append(plan.available_col)
                if plan.task != "time_series" or not self.options.get("target_fill"):
                    keys.extend(plan.outcomes)
                elif not set(plan.outcomes).issubset(frame):
                    raise ValueError("Série cible absente.")
                keys.extend(v for k, v in self.options.items() if k.endswith("_col") and k != "next_col")
            required = [c for c in keys if c]
            if set(self.cols+required)-set(frame) or frame[required].isna().any().any():
                raise ValueError("Colonnes attendues absentes ou rôles incomplets.")
            if plan.id_col in required and not frame[plan.id_col].is_unique:
                raise ValueError("La clé de ligne doit être unique.")
            for c in (plan.time_col, plan.available_col):
                if c and c in required and not pd.api.types.is_numeric_dtype(frame[c]):
                    frame[c] = pd.to_datetime(frame[c], utc=True, errors="raise")
        if plan.available_col and (self.d[plan.available_col] < self.d[plan.time_col]).any():
            raise ValueError("Disponibilité antérieure à l’observation.")

    def complete(self, train, *others):
        """Fit one strategy or choose by nested masking on train only, never on a validation or score block.

        Parameters
        ----------
        train : pandas.DataFrame
            Development rows used to estimate parameters and transformations.
        *others : sequence
            Additional tables to transform with the training-fitted rules.

        Returns
        -------
        tuple
            Transformed training sample followed by the other partitions, all using rules estimated
            from training only.
        """
        p = self.plan
        if p.imputation is None:
            return tuple(frame[self.cols] for frame in (train, *others))
        grid = imputation_grid(p.imputation)
        if None in grid.values():
            raise ValueError("Pour ce parcours, choisir des méthodes explicites ou omettre imputation.")
        if len(grid) == 1:
            imp = make_imputer(next(iter(grid.values())), self.cols, p.time_col, p.history_col or p.group_col, self.seed)
            imp.fit(train)
        else:
            group, history, folds = p.group_col, p.history_col, p.folds
            grouped = p.task in ("sequence", "ranking", "segmentation")
            if grouped:
                # Positions repeat across sequences. An individual image only permits pixel masking.
                groups = train[group].nunique()
                if p.task == "segmentation" and groups == 1:
                    history, group, grouped = history or group, None, False
                    folds = min(folds, len(train))
                else:
                    folds = min(folds, groups)
            report = compare_imputations(train, p.imputation, columns=self.cols, folds=folds,
                                         time_col=p.time_col, group_col=group, gap=p.gap,
                                         random_state=self.seed, history_col=history, split_by_group=grouped)
            self.tables["imputation_selection"] = report.leaderboard
            self.tables["imputation_details"] = report.details
            imp = report.imputer
        self.fitted["imputer"] = imp
        self.tables["imputation"] = imp.audit_
        return tuple(imp.transform(frame) for frame in (train, *others))

    def encode(self, train, *others):
        """Fit imputation and category support on train only, then transform all supplied blocks.

        Parameters
        ----------
        train : pandas.DataFrame
            Development rows used to estimate parameters and transformations.
        *others : sequence
            Additional tables to transform with the training-fitted rules.

        Returns
        -------
        tuple
            Transformed training sample followed by the other partitions, all using rules estimated
            from training only.
        """
        for field in self.cols:
            if train[field].nunique() > 1 and any(
                train[field].astype(object).equals(train[y].astype(object)) for y in self.plan.outcomes
            ):
                raise ValueError(f"Copie de la cible dans {field}. Vérifier la disponibilité de ce champ.")
        encoder = RobustPreprocessor(gaussian=False, min_support=0, quantiles=(0., 1.))
        initial, *rest = self.complete(train, *others)
        x = encoder.fit_transform(initial)
        self.fitted["encoder"] = encoder
        if others and self.plan.stability and others[-1] is not train:
            drift = covariate_shift(train, others[-1], columns=self.cols)
            drift["review"] = ((drift.psi > self.plan.max_psi) |
                               ((drift.target_missing-drift.reference_missing).abs() > self.plan.max_missing_change))
            self.tables["stability"] = drift
        if self.test is not None and others and others[-1] is not self.test and self.plan.stability:
            self.tables["scoring_shift"] = covariate_shift(train, self.test, columns=self.cols)
        return (x, *(encoder.transform(other) for other in rest))

    def result(self, frame, output, **metrics):
        """Attach original keys to row predictions and preserve diagnostics and trained models.

        Parameters
        ----------
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        output : pandas.DataFrame
            Predictions or derived quantities indexed by their observation or entity keys.
        **metrics : dict
            Named performance measures and their estimated values.

        Returns
        -------
        TaskResult
            Output, diagnostics and trained components collected during this study.
        """
        out = pd.DataFrame(output).reset_index(drop=True)
        if len(frame) != len(out):
            raise ValueError("Une sortie par observation est attendue.")
        key = self.plan.id_col
        out.index = pd.Index(frame[key].to_numpy() if key else frame.index, name=key or "id")
        return TaskResult(out, metrics, self.tables, self.fitted)


def positive(value, name):
    """Return a positive integer setting, rejecting booleans and implicit truncation.

    Parameters
    ----------
    value : float or array-like
        Candidate numeric setting whose positivity must be checked.
    name : str
        Human-readable identifier used in tables and diagnostic messages.

    Returns
    -------
    float or array-like
        Checked value on its original scale.
    """
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} doit être un entier positif.")
    return value
