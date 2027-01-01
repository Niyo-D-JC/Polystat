"""Reproducible, small examples of every specialized notebook with artificial inputs."""
from pathlib import Path
import numpy as np
import pandas as pd

import polystat as ps


def examples():
    """Build small artificial datasets covering the specialized task catalog.

    Yields
    ------
    tuple
        Task identifier, source DataFrame and task settings suitable for run_task or
        starter_notebook.
    """
    rng = np.random.default_rng(42)
    n = 180
    x = rng.normal(size=(n, 3))
    base = pd.DataFrame(x, columns=["a", "b", "c"])
    # Variantes sur les mêmes mesures, sans créer de notebook.
    # groupes = ps.run_task(base, "clustering", k=3)
    # atypiques = ps.run_task(base, "anomaly", contamination=.03)
    # print(groupes.metrics, atypiques.metrics)
    base["id"] = np.arange(n)
    y = x[:, 0]+x[:, 1]+rng.normal(size=n)
    for task in ("clustering", "reduction", "anomaly", "density"):
        yield task, base, {}
    baskets = pd.DataFrame({"customer":np.repeat(np.arange(45), 4), "product":rng.integers(0, 10, n)})
    yield "association", baskets, dict(transaction_col="customer", item_col="product", min_confidence=.1)
    yield "recommendation", baskets, dict(user_col="customer", item_col="product")
    yield "graph", pd.DataFrame({"a":[1,2,3,4,5,6,3], "b":[2,3,1,5,6,4,4]}), dict(source_col="a", destination_col="b")
    yield "time_series", pd.DataFrame({"date":pd.date_range("2020-01-01", periods=n), "value":y.cumsum()}), dict(target="value")
    group = np.repeat(np.arange(30), 6)
    yield "ranking", base.assign(query=group, grade=rng.integers(0, 5, n)), dict(group_col="query", target="grade")
    exposure = rng.uniform(.1, 1, n)
    yield "count", base.assign(exposure=exposure, claims=rng.poisson(exposure*np.exp(.2*y))), dict(target="claims", exposure_col="exposure")
    yield "ordinal", base.assign(grade=np.digitize(y, [-1., 1.])), dict(target="grade", order=[0, 1, 2])
    yield "multilabel", base.assign(m=y>0, p=y<1), dict(target=["m", "p"])
    yield "sequence", base.assign(path=group, pos=np.arange(n)%6, tag=y>0), dict(target="tag", group_col="path", time_col="pos")
    pixels = pd.DataFrame(dict(scene=1, col=np.arange(n)%15, row=np.arange(n)//15, value=(np.arange(n)%15>7).astype(int)))
    yield "segmentation", pixels, dict(group_col="scene", x_col="col", y_col="row", k=2)
    action = rng.integers(0, 2, n)
    yield "causal", base.assign(action=action, benefit=y+2*action), dict(target="benefit", treatment_col="action")
    transitions = pd.DataFrame(dict(state=[0, 0, 1, 1], move=[0, 1, 0, 1], reward=[1., 0., 4., 2.],
                                    successor=[0, 1, 1, 1], done=[1, 0, 1, 1]))
    yield "reinforcement", transitions, dict(state_col="state", action_col="move", reward_col="reward",
            next_col="successor", terminal_col="done", discount=.9)
    yield "optimization", pd.DataFrame(dict(cost=[2., 4., 5.], gain=[4., 6., 8.])), dict(target="gain", cost_col="cost", budget=7, integer=True)
    yield "generation", base.assign(category=np.where(y > 0, "A", "B")), dict(samples=50)
    yield "uncertainty", base.assign(amount=y), dict(target="amount", coverage=.9)


if __name__ == "__main__":
    for task, data, options in examples():
        # Pour ne produire que les études de séries temporelles et de comptage.
        # if task not in {"time_series", "count"}:
        #     continue
        # Pour inspecter le résultat de la tâche avant la génération du carnet.
        # calcul = ps.run_task(data, task, lazy=True, **options)
        # print(calcul.collect().metrics)
        print(ps.starter_notebook(data, Path("artifacts")/"starters"/(task+".ipynb"),
                                  task=task, overwrite=True, **options))
