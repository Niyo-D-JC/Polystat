"""Reconciled financial attribution using full counterfactual revaluations."""
from .progress import track
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

from .common import DEFAULT_RANDOM_STATE
from .data import as_frame


@dataclass
class Attribution:
    """Represent a reconciled change between two valuations with contributions by driver and
    observation.

    Attributes
    ----------
    detail : pandas.DataFrame
        Row-level contributions underlying the aggregate results.
    drivers : list
        Driver names labeling the components of the change in value.
    method : str
        Attribution algorithm controlling how interactions are allocated among drivers.
    standard_errors : pandas.DataFrame
        Simulation error of each estimated contribution when sampling permutations.
    """
    detail: pd.DataFrame
    drivers: list
    method: str
    standard_errors: pd.DataFrame

    @property
    def totals(self):
        """Aggregate each driver's signed contribution across the reconciled population.

        Returns
        -------
        pandas.Series
            Signed portfolio change attributed to each driver.
        """
        return self.detail.sum()

    def by_group(self, groups):
        """Sum contributions by the supplied observation groups for a segmented reconciliation.

        Parameters
        ----------
        groups : array-like
            Group identifier for each row, keeping dependent observations together.

        Returns
        -------
        pandas.DataFrame
            Contributions summed within groups, in the same units as the valuation.
        """
        if not isinstance(groups, pd.Series) or not groups.index.is_unique:
            raise ValueError("Provide a Series indexed by identifier.")
        keys = groups.reindex(self.detail.index)
        if keys.isna().any():
            raise ValueError("A group is required for every opening or closing position.")
        return self.detail.groupby(keys, observed=True).sum()

    def plot(self):
        """Build an interactive chart of each driver's contribution to the valuation change.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure ready for notebook display or export as HTML.
        """
        import plotly.graph_objects as go
        from .visuals import _style
        keys = ["opening", "entries", "exits", *self.drivers, "closing"]
        fig = go.Figure(go.Waterfall(x=keys, y=self.totals[keys],
                        measure=["absolute"]+["relative"]*(len(keys)-2)+["total"],
                        increasing_marker_color="#16776e", decreasing_marker_color="#ba3e59",
                        totals_marker_color="#234e83", hovertemplate="%{x} · %{y:,.2f}<extra></extra>"))
        return _style(fig, "Variation réconciliée", 430)


def financial_attribution(before, after, *, id_col, factors, value, method="shapley",
                          permutations=500, random_state=DEFAULT_RANDOM_STATE):
    """Explain values per common position. Entrants/exits are attributed separately.

    factors maps each driver to a non-overlapping collection of fields. The
    vectorized valuation function must act independently on each indexed row.

    Parameters
    ----------
    before : pandas.DataFrame
        Starting and ending snapshots linked by stable position identifiers.
    after : pandas.DataFrame
        Starting and ending snapshots linked by stable position identifiers.
    id_col : str
        Unique observation or entity key used to align records across tables.
    factors : mapping
        Driver labels mapped to the input columns that must change together.
    value : callable
        Valuation function returning one amount per row in input order.
    method : str, default='shapley'
        Attribution algorithm controlling how interactions are allocated among drivers.
    permutations : int, default=500
        Number of random permutations used to approximate the statistic.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    Attribution
        Position-level changes reconciled to total value change. A positive contribution increases
        the reported value.
    """
    if method not in ("sequential", "shapley", "sampled"):
        raise ValueError("Expected sequential, shapley or sampled.")
    names = list(factors)
    groups = [[v] if isinstance(v, str) else list(v) for v in factors.values()]
    cols = sum(groups, [])
    if (not names or not all(groups) or len(set(cols)) != len(cols) or id_col in cols
            or set(names) & {"opening", "entries", "exits", "closing", "residual"}
            or method == "shapley" and len(names) > 12
            or method == "sampled" and (not isinstance(permutations, int) or permutations < 2)):
        raise ValueError("Check driver groups. Use sampled Shapley for more than 12 factors.")
    a, b = [as_frame(x).set_index(id_col, verify_integrity=True) for x in (before, after)]
    if a.index.hasnans or b.index.hasnans or set(a) != set(b) or not set(cols).issubset(a):
        raise ValueError("Comparable schemas and nonmissing position identifiers required.")
    same = a.index.intersection(b.index, sort=False)
    left, right = a.loc[same], b.loc[same, a.columns]
    for c in set(a)-set(cols):
        if not left[c].equals(right[c]):
            raise ValueError(f"Unattributed change in {c}. Include it in a factor or drop it.")

    def evaluate(frame):
        """Evaluate the user valuation on one hybrid input table and check the returned observation
        count.

        Parameters
        ----------
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        """
        if frame.empty:
            return pd.Series(index=frame.index, dtype=float)
        result = value(frame.copy())
        if isinstance(result, pd.Series) and not result.index.equals(frame.index):
            raise ValueError("Valuation changed identifier order.")
        v = np.asarray(result, float)
        if v.shape != (len(frame),) or not np.isfinite(v).all():
            raise ValueError("Return one finite value per position.")
        return pd.Series(v, index=frame.index)

    out = pd.DataFrame(index=a.index.union(b.index, sort=False))
    out["opening"] = evaluate(a).reindex(out.index, fill_value=0.)
    out["closing"] = evaluate(b).reindex(out.index, fill_value=0.)
    out["entries"] = out.closing.where(~out.index.isin(a.index), 0.)
    out["exits"] = -out.opening.where(~out.index.isin(b.index), 0.)
    d = len(names)
    effects = np.zeros((len(same), d))
    se = np.zeros_like(effects)
    initial = out.loc[same, "opening"].to_numpy()
    final = out.loc[same, "closing"].to_numpy()

    def replace(frame, j):
        """Substitute the ending values for all fields belonging to driver j.

        Parameters
        ----------
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        j : int
            Position of the driver to replace in this hybrid portfolio.
        """
        for c in groups[j]:
            frame[c] = right[c]

    if method == "shapley":
        # Accumulate each coalition's signed coefficient once, no 2^d-by-n cache.
        for mask in track(range(1 << d), "Coalitions exactes"):
            frame = left.copy()
            inside = np.array([bool(mask & (1 << j)) for j in range(d)])
            for j in np.flatnonzero(inside):
                replace(frame, j)
            v = evaluate(frame).to_numpy()
            k = mask.bit_count()
            weight = np.zeros(d)
            if k:
                weight[inside] = 1/(d*comb(d-1, k-1))
            if k < d:
                weight[~inside] = -1/(d*comb(d-1, k))
            effects += (v-initial)[:, None]*weight
    else:
        rng = np.random.default_rng(random_state)
        count = 1 if method == "sequential" else permutations
        for i in track(range(1, count+1), "Permutations"):
            order = range(d) if method == "sequential" else rng.permutation(d)
            frame, prev = left.copy(), initial
            for j in order:
                replace(frame, j)
                v = evaluate(frame).to_numpy()
                delta = v-prev
                err = delta-effects[:, j]
                effects[:, j] += err/i
                se[:, j] += err*(delta-effects[:, j])
                prev = v
        if count > 1:
            se = np.sqrt(np.maximum(0., se/(count*(count-1))))
    out[names] = pd.DataFrame(effects, columns=names, index=same).reindex(out.index, fill_value=0.)
    out["residual"] = out.closing-out.opening-out.entries-out.exits-out[names].sum(axis=1)
    if not np.allclose(initial+effects.sum(axis=1), final, rtol=1e-9, atol=1e-8):
        raise ValueError("Non-reconciling valuation. Check interactions across rows or randomness.")
    return Attribution(out, names, method, pd.DataFrame(se, index=same, columns=names))


def ifrs9_attribution(before, after, *, method="shapley", permutations=100, random_state=DEFAULT_RANDOM_STATE):
    """Revalue annual conditional PD paths with the existing monthly IFRS 9 engine.

    Each snapshot is (contracts, paths, weights) in ifrs9_ecl's canonical schema.
    Require a common month/scenario grid for surviving contracts. Stage 3 changes
    require usable counterfactual receipts and performing inputs on both dates.

    Parameters
    ----------
    before : mapping
        Contract, scenario and probability inputs for the corresponding ECL calculation.
    after : mapping
        Contract, scenario and probability inputs for the corresponding ECL calculation.
    method : str, default='shapley'
        Attribution algorithm controlling how interactions are allocated among drivers.
    permutations : int, default=100
        Number of random permutations used to approximate the statistic.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    Attribution
        Position-level changes reconciled to total value change. A positive contribution increases
        the reported value.
    """
    from .credit import ifrs9_ecl
    snapshots = []
    for contracts, paths, weights in (before, after):
        c, p = as_frame(contracts), as_frame(paths)
        original = ifrs9_ecl(c, p, weights).contracts.ecl
        snapshots.append((c.set_index("id"), p.set_index(["id", "scenario", "month"]), weights, original))
    (a, x, wa, initial), (b, y, wb, final) = snapshots
    same = a.index.intersection(b.index, sort=False)
    if set(wa) != set(wb) or not np.array_equal(a.loc[same, "months"], b.loc[same, "months"]):
        raise ValueError("Align scenario names and remaining horizons before attribution.")
    x = x[x.index.get_level_values("id").isin(same)]
    y = y.reindex(x.index)
    a, b = a.loc[same], b.loc[same]
    fields = {"stage": ("contracts", ["stage"]), "eir": ("contracts", ["eir"]),
              "pd": ("paths", ["pd"]), "lgd": ("paths", ["lgd"]), "ead": ("paths", ["ead"]),
              "recovery": ("both", ["gross", "cashflow"]), "mix": ("weights", [])}
    if len(same):
        performing = (a.stage != 3) | (b.stage != 3)
        workout = (a.stage == 3) | (b.stage == 3)
        for contracts, paths in ((a, x), (b, y)):
            for col in ("pd", "lgd", "ead", "cashflow"):
                use = workout if col == "cashflow" else performing
                mask = paths.index.get_level_values("id").isin(same[use])
                if mask.any() and (col not in paths or paths.loc[mask, col].isna().any()):
                    raise ValueError(f"Missing counterfactual values for {col}.")
            if workout.any() and ("gross" not in contracts or contracts.loc[workout, "gross"].isna().any()):
                raise ValueError("Missing counterfactual gross balance.")

    def indicators(index, value):
        """Build aligned indicator data for the requested portfolio index and scenario value.

        Parameters
        ----------
        index : pandas.Index
            Row labels used to align values and restore the output order.
        value : scalar
            Indicator setting applied to every position in the snapshot.
        """
        frame = pd.DataFrame(index=index)
        for name in fields:
            frame[name] = value
        return frame.reset_index()

    def reprice(flags):
        """Recompute expected losses for the selected combination of initial and final risk drivers.

        Parameters
        ----------
        flags : pandas.DataFrame
            Indicators selecting the starting or ending assumption for each driver.
        """
        row = flags.iloc[0]
        if not row.any():
            return initial.loc[flags.index]
        if row.all():
            return final.loc[flags.index]
        c, p = a.copy(), x.copy()
        for key, (kind, names) in fields.items():
            if not row[key]:
                continue
            for name in names:
                if kind in ("contracts", "both") and name in b:
                    c[name] = b[name]
                if kind in ("paths", "both") and name in y:
                    p[name] = y[name]
        values = ifrs9_ecl(c.reset_index(), p.reset_index(), wb if row.mix else wa)
        return values.contracts.ecl.reindex(flags.index)

    return financial_attribution(indicators(initial.index, 0), indicators(final.index, 1),
        id_col="id", factors={key: key for key in fields}, value=reprice, method=method,
        permutations=permutations, random_state=random_state)
