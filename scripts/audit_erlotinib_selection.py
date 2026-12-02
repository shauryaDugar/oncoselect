"""Compare saved erlotinib selections with matched random draws and published hits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from oncoselect.data import ARMS, cohort, load
from oncoselect.evaluate import eligible, prepared, random_panels
from scripts.evaluation_inputs import open_result, prepared_data, read_json


GENE = "PIK3CB"
METHODS = ("llm_pairs", "statistical_same_candidate_pool", "statistical_matched_columns")
RANDOM = ("random_same_candidate_pool", "random_matched_genes")
MATCHED_STAT = "statistical_same_pool_same_gene_and_measurement_counts"
SHARED_RANDOM = "random_same_pool_shared_gene_ranking"


def load_hits(evaluation, lee_workbook):
    with open_result(evaluation, "crispr/hcc827_published_hits.csv") as stream:
        zeng = pd.read_csv(stream)
    sets = {"pik3cb": {GENE}}
    for threshold, cutoff in (("broad", -3), ("stringent", -4)):
        for direction, sign in (("sensitizing", -1), ("resistance", 1)):
            rows = zeng[zeng["direction"].eq(direction)]
            scores = rows["rsa"].le(cutoff) & (sign * rows["quartile_z"]).ge(1)
            sets[f"zeng_{threshold}_{direction}"] = set(rows.loc[scores, "gene"])
        sets[f"zeng_{threshold}_either_direction"] = (
            sets[f"zeng_{threshold}_sensitizing"] | sets[f"zeng_{threshold}_resistance"]
        )
    if lee_workbook:
        for sheet, label, expected in (
            ("ST3", "lee_day14_guide_screen", 1945),
            ("ST4", "lee_high_confidence", 81),
        ):
            table = pd.read_excel(lee_workbook, sheet_name=sheet, header=1, usecols=["Gene"])
            genes = set(table["Gene"].dropna().str.strip().str.upper())
            if len(genes) != expected:
                raise ValueError(f"{sheet} does not reproduce the published gene count")
            sets[label] = genes
    return sets


def matched_statistical(columns, reference, train, y, candidates):
    """Maximize summed absolute training correlations under the Llama panel's slots."""
    template = {}
    for index in reference:
        gene, measurement = columns[index]
        template.setdefault(gene, []).append(measurement)
    by_gene = {}
    for index, (gene, measurement) in enumerate(columns):
        if gene in candidates:
            by_gene.setdefault(gene, {})[measurement] = index
    genes = list(by_gene)
    strength = np.abs(train.T @ (y - y.mean()))
    weights = np.full((len(template), len(genes)), -np.inf)
    for slot, measurements in enumerate(template.values()):
        for index, gene in enumerate(genes):
            available = by_gene[gene]
            if set(measurements) <= available.keys():
                weights[slot, index] = sum(strength[available[m]] for m in measurements)
    _, assignment = linear_sum_assignment(weights, maximize=True)
    return [columns[by_gene[genes[i]][m]]
            for i, measurements in zip(assignment, template.values()) for m in measurements]


def verify_random_panels(columns, reference, seed, draws, pool, family, saved):
    panels = random_panels(columns, reference, seed, draws, False, pool=pool, label=family)
    for name, use in panels.items():
        pairs = set(saved.loc[saved["method"].eq(name), ["gene", "measurement"]].itertuples(
            index=False, name=None
        ))
        if pairs != {columns[i] for i in use}:
            raise ValueError(f"{family} does not reproduce the saved panel {name}")


def shared_ranking_panels(columns, reference, candidates, priorities):
    """Reuse each random gene ranking across folds while matching the panel's slots."""
    template = {}
    for index in reference:
        gene, measurement = columns[index]
        template.setdefault(gene, set()).add(measurement)
    available = {gene: set() for gene in candidates}
    for gene, measurement in columns:
        if gene in available:
            available[gene].add(measurement)
    feasible = np.array([[slot <= available[gene] for gene in candidates]
                         for slot in template.values()])
    for priority in priorities:
        _, assignment = linear_sum_assignment(np.where(feasible, priority, -np.inf), maximize=True)
        yield {candidates[i] for i in assignment}


def summarize_random(simulations, reference):
    results = []
    for (arm, family, target), panels in simulations.items():
        scores = np.array(panels)
        llm = np.array(reference[arm, target])
        llm_folds = np.count_nonzero(llm)
        results.append({
            "arm": arm, "random_family": family, "target": target, "draws": scores.shape[1],
            "folds": scores.shape[0],
            "llama_median_hits": float(np.median(llm)), "llama_folds_with_hit": llm_folds,
            "random_median_hits": float(np.median(np.median(scores, axis=0))),
            "random_panel_fraction_with_hit": float((scores > 0).mean()),
            "random_draw_fraction_at_least_llama_median": float(
                (np.median(scores, axis=0) >= np.median(llm)).mean()
            ),
            "random_draw_fraction_at_least_llama_folds_with_hit": float(
                (np.count_nonzero(scores, axis=0) >= llm_folds).mean()
            ),
            "random_draws_with_hit_in_all_folds": int((scores > 0).all(axis=0).sum()),
        })
    return results


def audit(evaluation, processed, lee_workbook, draws, out):
    settings = read_json(evaluation, "evaluation/run_settings.json")["erlotinib"]["config"]
    candidates = set(settings["drugs"]["erlotinib"]["genes"].split())
    candidate_order = sorted(candidates)
    priorities = np.random.default_rng(settings["seed"] + 7_000_000).random(
        (draws, len(candidate_order))
    )
    response, _, blocks = load(processed)
    ids = cohort(response["erlotinib"], blocks, ARMS["dna_expression"])
    y = response.loc[ids, "erlotinib"].to_numpy()
    with open_result(evaluation, "evaluation/selected_features.csv") as stream:
        features = pd.read_csv(stream)
    features = features[features["drug"].eq("erlotinib")]
    with open_result(evaluation, "evaluation/predictions.csv") as stream:
        all_preds = pd.read_csv(
            stream, usecols=["drug", "arm", "method", "model_id", "fold", "observed"]
        )
    tests = all_preds[all_preds["drug"].eq("erlotinib") & all_preds["method"].eq("mean")]
    hits = load_hits(evaluation, lee_workbook)
    records = []
    simulations, llama_overlap = {}, {}
    for arm, modalities in ARMS.items():
        arm_tests = tests[tests["arm"].eq(arm)].set_index("model_id").loc[ids]
        if len(arm_tests) != len(ids) or not np.allclose(arm_tests["observed"], y):
            raise ValueError("The archived and reconstructed test rows disagree")
        if set(arm_tests["fold"]) != set(range(1, settings["outer_folds"] + 1)):
            raise ValueError("The archived run is missing folds")
        columns = [(g, m) for m in modalities for g in blocks[m].columns]
        matrix = np.concatenate([blocks[m].loc[ids].to_numpy() for m in modalities], axis=1)
        for fold in range(1, settings["outer_folds"] + 1):
            train_ids = np.flatnonzero(arm_tests["fold"].ne(fold).to_numpy())
            row = features[features["arm"].eq(arm) & features["fold"].eq(fold)]
            usable = eligible(matrix[train_ids], columns, settings)
            available = [columns[i] for i in usable]
            slot_index = {pair: i for i, pair in enumerate(available)}
            original = row[row["method"].eq("llm_pairs")]
            reference = [
                slot_index[pair]
                for pair in original[["gene", "measurement"]].itertuples(index=False, name=None)
            ]
            raw_train = matrix[np.ix_(train_ids, usable)]
            train, _ = prepared(raw_train, raw_train[:0])
            matched = matched_statistical(available, reference, train, y[train_ids], candidates)
            matched = pd.DataFrame(matched, columns=["gene", "measurement"]).assign(
                method=MATCHED_STAT, coefficient=np.nan
            )
            keep = row["method"].isin(METHODS) | row["method"].str.startswith(RANDOM)
            for method, panel in pd.concat([row.loc[keep], matched]).groupby("method"):
                selected = set(panel["gene"])
                gene_rows = panel[panel["gene"].eq(GENE)]
                record = {
                    "arm": arm, "fold": fold, "method": method, "genes": len(selected),
                    "measurements": len(panel),
                    "pik3cb_measurements": ";".join(sorted(gene_rows["measurement"])),
                    "pik3cb_used_by_regression": (
                        None if method == MATCHED_STAT else
                        bool((gene_rows["coefficient"].fillna(0) != 0).any())
                    ),
                }
                for name, genes in hits.items():
                    shared = selected & genes
                    record[name] = len(shared)
                    if name != "pik3cb":
                        record[f"{name}_genes"] = ";".join(sorted(shared))
                    if method == "llm_pairs":
                        llama_overlap.setdefault((arm, name), []).append(len(shared))
                records.append(record)

            seed = settings["seed"] + 10000 * fold
            for family, pool, offset in zip(RANDOM, (candidates, None), (1_000_000, 0)):
                verify_random_panels(available, reference, seed + offset, settings["random_draws"],
                                     pool, family, row)
                panels = random_panels(available, reference, seed + offset + 3_000_000, draws,
                                       False, pool=pool, label=family)
                genes = [{available[i][0] for i in use} for use in panels.values()]
                for name, target in hits.items():
                    scores = [len(panel & target) for panel in genes]
                    simulations.setdefault((arm, family, name), []).append(scores)
            shared = list(shared_ranking_panels(available, reference, candidate_order, priorities))
            for name, target in hits.items():
                scores = [len(panel & target) for panel in shared]
                simulations.setdefault((arm, SHARED_RANDOM, name), []).append(scores)
            print(f"Verified {arm} fold {fold} and scored {3 * draws:,} new panels.", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "selected_panels.csv", index=False)
    pd.DataFrame(summarize_random(simulations, llama_overlap)).to_csv(
        out / "matched_random_calibration.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Final evaluation directory or ZIP")
    parser.add_argument("data", type=Path, help="Prepared data directory or handoff ZIP")
    parser.add_argument("--lee-workbook", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--out", type=Path, default=Path("outputs/erlotinib_audit"))
    args = parser.parse_args()
    if not 1 <= args.draws <= 10_000:
        parser.error("--draws must be between 1 and 10000 to avoid reusing seeds between folds")

    with prepared_data(args.data, args.evaluation) as processed, threadpool_limits(1):
        audit(args.evaluation, processed, args.lee_workbook, args.draws, args.out)


if __name__ == "__main__":
    main()
