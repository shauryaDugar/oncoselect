"""Replay the erlotinib panels and compare removing or replacing PIK3CB."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from oncoselect.data import ARMS, load
from oncoselect.evaluate import eligible, fit_predict, groups_for, prepared, scores
from scripts.evaluation_inputs import open_result, prepared_data, read_json

GENE = "PIK3CB"
MODES = ("original", "remove", "replace")


def select(values, columns, ranking, train_idx, config):
    keep = eligible(values[train_idx], columns, config)
    positions = {columns[i]: i for i in keep}
    ranked = [positions[pair] for pair in ranking if pair in positions]
    reference = ranked[:config["pair_budget"]]
    reduced = [i for i in reference if columns[i][0] != GENE]
    counts = Counter(columns[i][1] for i in reference if columns[i][0] == GENE)
    replacements = []
    for i in ranked[len(reference):]:
        gene, modality = columns[i]
        if gene != GENE and counts[modality] > 0:
            counts[modality] -= 1
            replacements.append(i)
    return {"original": reference, "remove": reduced, "replace": reduced + replacements}


def split_inputs(panels, values, train_idx, test_idx):
    return {
        mode: prepared(values[np.ix_(train_idx, cols)], values[np.ix_(test_idx, cols)])
        for mode, cols in panels.items()
    }


def paired_interval(y, reference, alternative, groups):
    labels = np.unique(groups, return_inverse=True)[1]
    sizes = np.bincount(labels)
    n_groups = len(sizes)
    draws = np.random.default_rng(41).multinomial(n_groups, [1 / n_groups] * n_groups, size=1000)
    sums = np.bincount(labels, weights=y)
    squares = np.bincount(labels, weights=y * y)
    tss = draws @ squares - (draws @ sums) ** 2 / (draws @ sizes)
    diffs = np.bincount(labels, weights=(y-reference)**2 - (y-alternative)**2)
    return np.quantile((draws @ diffs) / tss, [.025, .975])


def ablate(evaluation, processed, destination):
    response, meta, blocks = load(processed)
    cfg = read_json(evaluation, "evaluation/run_settings.json")["erlotinib"]["config"]
    ranks = read_json(evaluation, "llm/rankings.json")["erlotinib"]
    with open_result(evaluation, "evaluation/predictions.csv") as stream:
        archived = pd.read_csv(stream)
    archived = archived[(archived.drug == "erlotinib") & (archived.method == "llm_pairs")]
    with open_result(evaluation, "evaluation/selected_features.csv") as stream:
        features = pd.read_csv(stream)
    features = features[(features.drug == "erlotinib") & (features.method == "llm_pairs")]
    ids = np.array(sorted(archived.model_id.unique()))
    y = response.loc[ids, "erlotinib"].to_numpy()
    groups = groups_for(meta.loc[ids])
    grid = [(a, r) for a in cfg["alpha_fractions"] for r in cfg["l1_ratios"]]
    records, fold_rows = [], []
    with threadpool_limits(1):
        for arm, modalities in ARMS.items():
            ranking = [(r["gene"], r["measurement"]) for r in ranks[arm]]
            candidate_set = set(ranking)
            columns = [(g, m) for m in modalities for g in blocks[m].columns if (g, m) in candidate_set]
            values = np.column_stack([blocks[m].loc[ids, g].to_numpy() for g, m in columns])
            recorded = archived[archived.arm.eq(arm)].set_index("model_id").loc[ids]
            assert np.array_equal(recorded.observed.to_numpy(), y)
            fitted = {mode: np.full(len(ids), np.nan) for mode in MODES}
            outer = GroupKFold(n_splits=cfg["outer_folds"], shuffle=True, random_state=cfg["seed"])
            for fold, (tr, te) in enumerate(outer.split(y, groups=groups), 1):
                assert recorded.iloc[te].fold.eq(fold).all()
                panels = select(values, columns, ranking, tr, cfg)
                assert [columns[i] for i in panels["original"]] == list(
                    features[(features.arm == arm) & (features.fold == fold)][["gene", "measurement"]].itertuples(index=False, name=None)
                )
                inner = GroupKFold(n_splits=cfg["inner_folds"], shuffle=True, random_state=cfg["seed"]+10000*fold)
                loss = {mode: np.zeros(len(grid)) for mode in MODES}
                for a, b in inner.split(y[tr], groups=groups[tr]):
                    i, j = tr[a], tr[b]
                    sub = select(values, columns, ranking, i, cfg)
                    for mode, (xtr, xte) in split_inputs(sub, values, i, j).items():
                        for h, (fraction, l1) in enumerate(grid):
                            prediction, _, _, ok = fit_predict(xtr, xte, y[i], fraction, l1)
                            loss[mode][h] += ((prediction-y[j])**2).sum() if ok else np.inf
                for mode, (xtr, xte) in split_inputs(panels, values, tr, te).items():
                    best = int(loss[mode].argmin())
                    prediction, _, _, ok = fit_predict(xtr, xte, y[tr], *grid[best])
                    assert np.isfinite(loss[mode][best]) and ok
                    fitted[mode][te] = prediction
                    fold_rows.append({"arm": arm, "fold": fold, "mode": mode,
                                      "n_columns": xtr.shape[1], "alpha_fraction": grid[best][0], "l1_ratio": grid[best][1]})
            assert np.isfinite(np.stack(list(fitted.values()))).all()
            max_gap = float(np.max(np.abs(fitted["original"] - recorded.predicted.to_numpy())))
            if max_gap > 5e-5:
                raise ValueError(f"{arm}: original predictions differ by up to {max_gap:g}")
            anchor = scores(y, fitted["original"])["r2"]
            for mode, prediction in fitted.items():
                measures = scores(y, prediction)
                low, high = paired_interval(y, fitted["original"], prediction, groups)
                records.append({"arm": arm, "mode": mode, "n_lines": len(y), **measures,
                                "delta_r2": measures["r2"]-anchor, "delta_low": low, "delta_high": high,
                                "original_max_abs_prediction_gap": max_gap})
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(destination / "pik3cb_ablation.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(destination / "pik3cb_ablation_folds.csv", index=False)
    print(pd.DataFrame(records).round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Final evaluation directory or ZIP")
    parser.add_argument("data", type=Path, help="Prepared data directory or handoff ZIP")
    parser.add_argument("--out", type=Path, default=Path("outputs/erlotinib_audit"))
    args = parser.parse_args()
    with prepared_data(args.data, args.evaluation) as processed:
        ablate(args.evaluation, processed, args.out)


if __name__ == "__main__":
    main()
