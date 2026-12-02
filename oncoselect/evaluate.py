"""Nested, patient-grouped evaluation of feature-selection strategies."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .data import ARMS, cohort, load

LINEAGE_PANELS = {
    "lineage_plus_llm": "llm_pairs",
    "lineage_plus_statistical": "statistical_same_candidate_pool",
}
EXCLUSION_METHODS = {
    "all_eligible", "llm_pairs", "statistical_same_candidate_pool",
    "statistical_matched_columns", *LINEAGE_PANELS,
}
EXPRESSION_CHECKS = {
    "tepoxalin": ("ABCB1",),
    "disulfiram": ("MT1E", "MT2A"),
}


def eligible(train: np.ndarray, columns: list[tuple], config: dict) -> np.ndarray:
    observed = np.isfinite(train)
    count = observed.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        span = np.nanmax(train, axis=0) - np.nanmin(train, axis=0)
    keep = (count >= len(train) * (1 - config["maximum_missing_fraction"])) & (span > 1e-8)
    mutation = np.array([mod in {"hotspot", "damaging"} for _, mod in columns])
    carriers = (train[:, mutation] > 0).sum(axis=0)
    minimum = config["minimum_mutation_carriers"]
    keep[mutation] &= (carriers >= minimum) & (count[mutation] - carriers >= minimum)
    return np.flatnonzero(keep)


def prepared(train, test):
    median = np.nanmedian(train, axis=0)
    train = np.where(np.isnan(train), median, train)
    test = np.where(np.isnan(test), median, test)
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1
    return (train - center) / scale, (test - center) / scale


def random_panels(columns: list[tuple], reference: list[int], seed: int, draws: int, same_genes: bool,
                  *, pool: set[str] | None = None, label: str = "random_matched_genes"):
    # Each slot preserves the measurement pattern of one reference gene.
    choices = {}
    for i, (gene, modality) in enumerate(columns):
        if pool is None or gene in pool:
            choices.setdefault(gene, {})[modality] = i
    template = {}
    for i in reference:
        gene, modality = columns[i]
        template.setdefault(gene, set()).add(modality)
    pools = {pattern: [gene for gene, available in choices.items() if pattern <= available.keys()]
             for pattern in {frozenset(mods) for mods in template.values()}}
    slots = sorted(template.values(), key=lambda mods: len(pools[frozenset(mods)]))
    panels = {}
    for draw in range(draws):
        rng = np.random.default_rng(seed + draw)
        used = set()
        assignment = []
        # Prioritize constrained slots. Skip whole-pool shuffling when a
        # slot has many possible genes relative to the panel size.
        for _ in range(12):
            used.clear()
            assignment.clear()
            for mods in slots:
                pool = pools[frozenset(mods)]
                if len(pool) > 2 * len(slots):
                    gene = pool[rng.integers(len(pool))]
                    while gene in used:
                        gene = pool[rng.integers(len(pool))]
                else:
                    remaining = [gene for gene in pool if gene not in used]
                    if not remaining:
                        break
                    gene = remaining[rng.integers(len(remaining))]
                used.add(gene)
                assignment.append(gene)
            else:
                break
        if len(assignment) != len(slots):
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_bipartite_matching

            genes = rng.permutation(list(choices))
            adjacency = csr_matrix([[mods <= choices[gene].keys() for gene in genes] for mods in slots])
            matched = maximum_bipartite_matching(adjacency, perm_type="column")
            if (matched < 0).any():
                raise ValueError("Could not match the gene and measurement counts")
            assignment = [genes[j] for j in matched]
        panels[f"{label}_{draw + 1:02d}"] = [
            choices[gene][mod] for mods, gene in zip(slots, assignment) for mod in sorted(mods)
        ]
        if same_genes:
            panels[f"random_same_genes_measurements_{draw + 1:02d}"] = [
                int(i) for gene, mods in template.items()
                for i in rng.choice(list(choices[gene].values()), size=len(mods), replace=False)
            ]
    return panels


def build_panels(columns, train, y, rankings, config, seed):
    if not columns:
        raise ValueError("No eligible features in a training fold")
    index = {pair: i for i, pair in enumerate(columns)}
    panels = {"all_eligible": list(range(len(columns)))}
    if rankings is not None:
        ordered = [(entry["gene"], entry["measurement"]) for entry in rankings]
        reference = [index[pair] for pair in ordered if pair in index][:config["pair_budget"]]
        if not reference:
            raise ValueError("No LLM-nominated pairs survived this training fold; inspect selections and input coverage")
        panels["llm_pairs"] = reference
        genes = {columns[i][0] for i in reference}
        panels["llm_same_genes_all_measurements"] = [i for i, (gene, _) in enumerate(columns) if gene in genes]
    else:
        # Fixed provisional counts before LLM ranks exist. The LLM evaluation
        # reruns these baselines at the realized LLM budget.
        by_mod = {m: [i for i, (_, mod) in enumerate(columns) if m == mod]
                  for m in dict.fromkeys(mod for _, mod in columns)}
        reference = []
        genes = set()
        for offset in range(max(map(len, by_mod.values()))):
            for choices in by_mod.values():
                if offset < len(choices) and columns[choices[offset]][0] not in genes:
                    reference.append(choices[offset])
                    genes.add(columns[choices[offset]][0])
                    if len(reference) == config["pair_budget"]:
                        break
            if len(reference) == config["pair_budget"]:
                break

    # Standardized columns have equal scale, so the absolute covariance
    # ranking equals the absolute Pearson correlation ranking.
    scores = np.abs(train.T @ (y - y.mean()))
    counts = Counter(columns[i][1] for i in reference)
    ranked = np.argsort(-scores, kind="stable")
    def take_ranked(pool):
        ordered = [int(i) for i in ranked if pool is None or columns[i][0] in pool]
        by_modality = {}
        for i in ordered:
            by_modality.setdefault(columns[i][1], []).append(i)
        return [i for mod, count in counts.items() for i in by_modality.get(mod, [])[:count]]

    panels["statistical_matched_columns"] = take_ranked(None)
    if rankings is not None:
        candidates = set(config["drugs"][config["active_drug"]]["genes"].split())
        panels["statistical_same_candidate_pool"] = take_ranked(candidates)
    if not config.get("exclude_egfr_hotspot"):
        panels.update(random_panels(columns, reference, seed, config["random_draws"], rankings is not None))
    if config.get("final_analysis") and rankings is not None:
        for name, source in LINEAGE_PANELS.items():
            panels[name] = panels[source]
        if config.get("exclude_egfr_hotspot"):
            return {name: use for name, use in panels.items() if name in EXCLUSION_METHODS}
        panels.update(random_panels(columns, reference, seed + 1_000_000, config["random_draws"], False,
                                    pool=candidates, label="random_same_candidate_pool"))
        checks = EXPRESSION_CHECKS.get(config["active_drug"])
        if checks and config["active_arm"] == "dna_expression":
            panels["literature_expression"] = [index[(gene, "expression")] for gene in checks
                                               if (gene, "expression") in index]
    return panels


def make_split(x, y, train_ids, test_ids, columns, rankings, config, seed):
    indices = eligible(x[train_ids], columns, config)
    cols = [columns[i] for i in indices]
    train, test = prepared(x[np.ix_(train_ids, indices)], x[np.ix_(test_ids, indices)])
    panels = build_panels(cols, train, y[train_ids], rankings, config, seed)
    return cols, train, test, panels


def fit_predict(train, test, y, fraction, l1):
    if train.shape[1] == 0:
        return np.full(len(test), y.mean()), np.array([]), np.nan, True
    # Express the grid relative to the fold and panel-specific alpha that
    # shrinks every coefficient to zero.
    centered = y - y.mean()
    alpha_max = float(np.max(np.abs(train.T @ centered))) / (len(y) * l1)
    alpha = max(alpha_max * fraction, 1e-8)
    model = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000, tol=1e-4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(np.asfortranarray(train), y)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return model.predict(test), model.coef_, alpha, converged


def scores(y, yhat):
    residual = np.square(y - yhat)
    variance = np.square(y - y.mean()).sum()
    return {"rmse": np.sqrt(residual.mean()),
            "r2": 1 - residual.sum() / variance if variance > 0 else np.nan}


def groups_for(meta: pd.DataFrame) -> np.ndarray:
    return np.array([f"patient:{p}" if pd.notna(p) and str(p).strip() else f"model:{i}"
                     for i, p in meta["patient_id"].items()])


def lineage_offsets(train, test, y, train_lineage, test_lineage):
    """Remove training lineage means from X and y for an additive lineage model."""
    feature_means = pd.DataFrame(train).groupby(train_lineage).mean()
    response_means = pd.Series(y).groupby(train_lineage).mean()
    x_train_mean = feature_means.loc[train_lineage].to_numpy()
    x_test_mean = feature_means.reindex(test_lineage).fillna(pd.Series(train.mean(axis=0))).to_numpy()
    y_train_mean = response_means.loc[train_lineage].to_numpy()
    y_test_mean = response_means.reindex(test_lineage).fillna(y.mean()).to_numpy()
    return train - x_train_mean, test - x_test_mean, y - y_train_mean, y_test_mean


def panel_inputs(name, use, train, test, y, train_lineage, test_lineage):
    if name in LINEAGE_PANELS:
        return lineage_offsets(train[:, use], test[:, use], y, train_lineage, test_lineage)
    return train[:, use], test[:, use], y, None


def evaluate_drug(drug, ids, y, meta, blocks, arms, llm, config):
    config = {**config, "active_drug": drug}
    groups = groups_for(meta)
    lineage = meta["lineage"].fillna("Unknown").to_numpy()
    outer = list(GroupKFold(n_splits=config["outer_folds"], shuffle=True,
                            random_state=config["seed"]).split(y, groups=groups))
    if config.get("exclude_egfr_hotspot"):
        keep = ~(blocks["hotspot"].loc[ids, "EGFR"].to_numpy() > 0)
        outer = [(train[keep[train]], test[keep[test]]) for train, test in outer]
    predictions, folds, features = [], [], []

    def record(arm, method, fold, train_ids, test_ids, pred, chosen=(), coef=None, **details):
        genes = {g for g, _ in chosen}
        modality_counts = Counter(modality for _, modality in chosen)
        folds.append({"drug": drug, "arm": arm, "method": method, "fold": fold,
                      "n_train": len(train_ids), "n_test": len(test_ids),
                      "n_genes": len(genes), "n_features": len(chosen),
                      "n_nonzero": int(np.count_nonzero(coef)) if coef is not None else np.nan,
                      **{f"n_{mod}": modality_counts[mod] for mod in ARMS["dna_expression"]},
                      **scores(y[test_ids], pred), **details})
        predictions.extend({"drug": drug, "arm": arm, "method": method, "fold": fold, "model_id": ids[i],
                            "lineage": lineage[i], "observed": y[i], "predicted": v}
                           for i, v in zip(test_ids, pred))
        for (gene, modality), weight in zip(chosen, coef if coef is not None else []):
            if method != "all_eligible" or weight != 0:
                features.append({"drug": drug, "arm": arm, "method": method, "fold": fold,
                                 "gene": gene, "measurement": modality, "coefficient": weight})

    grid = list(product(config["alpha_fractions"], config["l1_ratios"]))
    for arm in arms:
        config["active_arm"] = arm
        modalities = ARMS[arm]
        columns = [(g, mod) for mod in modalities for g in blocks[mod].columns]
        x = np.concatenate([blocks[mod].loc[ids].to_numpy() for mod in modalities], axis=1)
        ranking = llm[drug][arm] if llm is not None else None
        for fold, (train_ids, test_ids) in enumerate(outer, 1):
            print(f"{drug} / {arm} / fold {fold}/{len(outer)}", flush=True)
            y_train = y[train_ids]
            mean = y_train.mean()
            record(arm, "mean", fold, train_ids, test_ids, np.full(len(test_ids), mean))
            by_lineage = pd.Series(y_train).groupby(lineage[train_ids]).mean()
            pred = pd.Series(lineage[test_ids]).map(by_lineage).fillna(mean).to_numpy()
            record(arm, "lineage_mean", fold, train_ids, test_ids, pred)
            if drug == "erlotinib" and ("EGFR", "hotspot") in columns:
                egfr = x[:, columns.index(("EGFR", "hotspot"))]
                groups_egfr = pd.Series(np.where(np.isnan(egfr), "missing", np.where(egfr > 0, "positive", "zero")))
                means = pd.Series(y_train).groupby(groups_egfr.iloc[train_ids].to_numpy()).mean()
                pred = groups_egfr.iloc[test_ids].map(means).fillna(mean).to_numpy()
                record(arm, "egfr_hotspot_mean", fold, train_ids, test_ids, pred,
                       chosen=[("EGFR", "hotspot")],
                       n_train_egfr_positive=int((egfr[train_ids] > 0).sum()),
                       n_test_egfr_positive=int((egfr[test_ids] > 0).sum()))
            seed = config["seed"] + 10000 * fold
            cols, train, test, panels = make_split(x, y, train_ids, test_ids, columns, ranking, config, seed)
            errors = {name: np.zeros(len(grid)) for name in panels}
            inner = GroupKFold(n_splits=config["inner_folds"], shuffle=True, random_state=seed)
            for inner_fold, (a, b) in enumerate(inner.split(y_train, groups=groups[train_ids]), 1):
                i, j = train_ids[a], train_ids[b]
                _, sub_train, sub_test, sub_panels = make_split(
                    x, y, i, j, columns, ranking, config, seed + 100 * inner_fold
                )
                for name, use in sub_panels.items():
                    train_panel, test_panel, target, offset = panel_inputs(
                        name, use, sub_train, sub_test, y[i], lineage[i], lineage[j]
                    )
                    for k, (fraction, l1) in enumerate(grid):
                        pred, _, _, converged = fit_predict(train_panel, test_panel, target, fraction, l1)
                        if offset is not None:
                            pred += offset
                        errors[name][k] += np.square(pred - y[j]).sum() if converged else np.inf
            for name, use in panels.items():
                index = int(np.argmin(errors[name]))
                fraction, l1 = grid[index]
                train_panel, test_panel, target, offset = panel_inputs(
                    name, use, train, test, y_train, lineage[train_ids], lineage[test_ids]
                )
                pred, coef, alpha, converged = fit_predict(train_panel, test_panel, target, fraction, l1)
                if offset is not None:
                    pred += offset
                record(arm, name, fold, train_ids, test_ids, pred, [cols[i] for i in use], coef,
                       alpha=alpha, alpha_fraction=fraction, l1_ratio=l1, converged=converged,
                       inner_grid_failed=not np.isfinite(errors[name][index]))
    return predictions, folds, features


def evaluate(data: Path, out: Path, config: dict, llm=None, only=None):
    response, models, blocks = load(data)
    preds, folds, features = [], [], []
    with threadpool_limits(limits=1):
        for drug in only or config["drugs"]:
            ids = cohort(response[drug], blocks, ARMS["dna_expression"])
            if len(ids) < config["minimum_samples"]:
                raise ValueError(f"{drug}: {len(ids)} matched lines, below minimum {config['minimum_samples']}")
            a, b, c = evaluate_drug(drug, ids, response.loc[ids, drug].to_numpy(), models.loc[ids],
                                    blocks, ARMS, llm, config)
            preds.extend(a)
            folds.extend(b)
            features.extend(c)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(features, columns=["drug", "arm", "method", "fold", "gene", "measurement", "coefficient"]
                 ).to_csv(out / "selected_features.csv", index=False)
    stability = []
    frame = pd.DataFrame(features)
    if not frame.empty:
        selected = frame[~frame["method"].str.startswith("random_") & frame["method"].ne("all_eligible")]
        for (drug, arm, method), rows in selected.groupby(["drug", "arm", "method"]):
            lists = {i: set(zip(sub["gene"], sub["measurement"])) for i, sub in rows.groupby("fold")}
            for left, right in combinations(sorted(lists), 2):
                a, b = lists[left], lists[right]
                ga, gb = {gene for gene, _ in a}, {gene for gene, _ in b}
                stability.append({"drug": drug, "arm": arm, "method": method, "fold_a": left,
                                  "fold_b": right, "pair_jaccard": len(a & b) / len(a | b),
                                  "gene_jaccard": len(ga & gb) / len(ga | gb)})
    pd.DataFrame(stability, columns=["drug", "arm", "method", "fold_a", "fold_b", "pair_jaccard", "gene_jaccard"]
                 ).to_csv(out / "selection_stability.csv", index=False)
