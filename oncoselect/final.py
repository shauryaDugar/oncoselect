"""Summaries and robustness checks for the full drug-response evaluation."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import ARMS, cohort, load
from .evaluate import groups_for, scores
from .report import evaluate_outputs, save, plt, COLORS


PRIMARY_COMPARISONS = [
    ("llm_pairs", "statistical_same_candidate_pool"),
    ("llm_pairs", "all_eligible"),
    ("lineage_plus_llm", "lineage_mean"),
    ("lineage_plus_statistical", "lineage_mean"),
    ("lineage_plus_llm", "lineage_plus_statistical"),
]
RANDOM_CONTROLS = (
    "random_matched_genes", "random_same_candidate_pool", "random_same_genes_measurements",
)
RUN_FILES = ("predictions.csv", "fold_metrics.csv", "selected_features.csv", "selection_stability.csv")


def paired_deltas(predictions, models, seed, n_resamples=1000):
    """Compare paired predictions, resampling patient groups with the fits held fixed."""
    results = []
    for (drug, arm), rows in predictions.groupby(["drug", "arm"]):
        keys = ["model_id", "fold"]
        outcomes = rows[rows["method"].eq("mean")].set_index(keys)["observed"].sort_index()
        if outcomes.empty or outcomes.index.get_level_values("model_id").has_duplicates:
            raise ValueError(f"{drug}/{arm}: missing or duplicate held-out cell lines")
        methods = rows.pivot(index=keys, columns="method", values="predicted").reindex(outcomes.index)
        if len(rows) != methods.size or methods.isna().any().any():
            raise ValueError(f"{drug}/{arm}: the methods do not share the same test rows")
        observed = rows.set_index(keys)["observed"]
        if not np.array_equal(observed.to_numpy(), outcomes.reindex(observed.index).to_numpy()):
            raise ValueError(f"{drug}/{arm}: observed responses differ between methods")
        ids = outcomes.index.get_level_values("model_id")
        group_labels = groups_for(models.loc[ids])
        grouped_folds = pd.Series(outcomes.index.get_level_values("fold")).groupby(group_labels).nunique()
        if grouped_folds.gt(1).any():
            raise ValueError(f"{drug}/{arm}: a patient group spans multiple test folds")
        _, labels = np.unique(group_labels, return_inverse=True)
        group_sizes = np.bincount(labels)
        n_groups = len(group_sizes)
        weights = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1 / n_groups),
                                                          size=n_resamples)
        y = outcomes.to_numpy()
        errors = methods.sub(y, axis=0).pow(2)
        group_errors = errors.groupby(labels).sum().reindex(np.arange(n_groups))
        resampled_error = weights @ group_errors.to_numpy()
        resampled_n = weights @ group_sizes
        resampled_y = weights @ np.bincount(labels, weights=y)
        variance = weights @ np.bincount(labels, weights=y ** 2) - resampled_y ** 2 / resampled_n
        valid = variance > 1e-10
        for method, reference in PRIMARY_COMPARISONS:
            a, b = [methods.columns.get_loc(name) for name in (method, reference)]
            delta = (resampled_error[valid, b] - resampled_error[valid, a]) / variance[valid]
            rmse_delta = (np.sqrt(resampled_error[:, a] / resampled_n)
                          - np.sqrt(resampled_error[:, b] / resampled_n))
            r2_low, r2_high = np.quantile(delta, [.025, .975]) if len(delta) else (np.nan, np.nan)
            rmse_low, rmse_high = np.quantile(rmse_delta, [.025, .975])
            result = scores(y, methods[method].to_numpy())
            baseline = scores(y, methods[reference].to_numpy())
            results.append({
                "drug": drug, "arm": arm, "method": method, "reference": reference,
                "n_lines": len(y), "n_patient_groups": n_groups, "bootstrap_draws": n_resamples,
                "valid_r2_draws": int(valid.sum()),
                "delta_r2": result["r2"] - baseline["r2"], "delta_r2_low": r2_low, "delta_r2_high": r2_high,
                "delta_rmse": result["rmse"] - baseline["rmse"],
                "delta_rmse_low": rmse_low, "delta_rmse_high": rmse_high,
            })
    return pd.DataFrame(results)


def check_panels(folds, config):
    """Check the realizable budget and matched measurement counts in every held-out fold."""
    for (drug, arm, fold), rows in folds.groupby(["drug", "arm", "fold"]):
        rows = rows.set_index("method", verify_integrity=True)
        reference = rows.loc["llm_pairs"]
        budget = reference["n_features"]
        if not 0 < budget <= config["pair_budget"]:
            raise ValueError(f"{drug}/{arm}/{fold}: invalid Llama panel size {budget}")
        matched = rows.loc[rows.index.str.startswith(("random_", "statistical_")) |
                           rows.index.isin(["lineage_plus_llm", "lineage_plus_statistical"])]
        if not matched["n_features"].eq(budget).all():
            raise ValueError(f"{drug}/{arm}/{fold}: unequal matched panel sizes")
        exact = matched.loc[~matched.index.str.startswith("random_same_genes_measurements_")]
        modalities = [f"n_{mod}" for mod in ARMS["dna_expression"]]
        if not exact[modalities].eq(reference[modalities]).all().all():
            raise ValueError(f"{drug}/{arm}/{fold}: unequal matched measurement counts")
        for family in RANDOM_CONTROLS:
            random = rows.loc[rows.index.str.startswith(family + "_")]
            if len(random) != config["random_draws"] or not random["n_genes"].eq(reference["n_genes"]).all():
                raise ValueError(f"{drug}/{arm}/{fold}: invalid {family} draws")


def robustness(out, predictions, blocks, config, revision):
    erlotinib = predictions[predictions["drug"].eq("erlotinib") & ~predictions["method"].str.startswith("random_")]
    if erlotinib.empty:
        return
    hotspot = blocks["hotspot"]["EGFR"]
    refit_dir = out / "egfr_refit" / "with_llm"
    refit_settings = refit_dir / "run_settings.json"
    refit = None
    if refit_settings.is_file():
        settings = json.loads(refit_settings.read_text())
        expected = {**config, "final_analysis": True, "exclude_egfr_hotspot": True}
        if settings["config"] != expected or settings["llm_revision"] != revision:
            raise ValueError("EGFR refit settings differ from the full erlotinib run. Rerun the refit.")
        refit = pd.read_csv(refit_dir / "predictions.csv")
    results = []
    for (arm, method), rows in erlotinib.groupby(["arm", "method"]):
        positive = rows["model_id"].map(hotspot).gt(0)
        comparisons = {"all_lines": rows, "nonpositive_scoring_only": rows[~positive]}
        if refit is not None:
            subset = refit[refit["arm"].eq(arm) & refit["method"].eq(method)]
            if not subset.empty:
                original = rows[~positive].set_index(["model_id", "fold"])["observed"].sort_index()
                rerun = subset.set_index(["model_id", "fold"])["observed"].sort_index()
                if not original.equals(rerun):
                    raise ValueError(f"EGFR refit and scoring-only samples differ for {arm}/{method}")
                comparisons["nonpositive_refit"] = subset
        for comparison, subset in comparisons.items():
            y, pred = subset["observed"].to_numpy(), subset["predicted"].to_numpy()
            rank_correlation = spearmanr(y, pred).statistic if np.ptp(y) and np.ptp(pred) else np.nan
            results.append({"arm": arm, "method": method, "comparison": comparison,
                            "n_lines": len(y), "n_hotspot_positive": int(subset["model_id"].map(hotspot).gt(0).sum()),
                            "spearman": rank_correlation, **scores(y, pred)})
    pd.DataFrame(results).to_csv(out / "evaluation" / "egfr_robustness.csv", index=False)


def summarize(data: Path, out: Path, config: dict, drugs: list[str]):
    response, models, blocks = load(data)
    combined = out / "evaluation"
    manifests = {}
    for drug in drugs:
        directory = out / "runs" / drug / "with_llm"
        settings = json.loads((directory / "run_settings.json").read_text())
        if settings["drugs"] != [drug] or settings["config"] != {**config, "final_analysis": True}:
            raise ValueError(f"Final settings differ for {drug}. Rerun final-evaluate for that drug.")
        manifests[drug] = settings
    if len({settings["llm_revision"] for settings in manifests.values()}) != 1:
        raise ValueError("Use one Llama checkpoint revision throughout the final evaluation")
    frames = {
        name: pd.concat([pd.read_csv(out / "runs" / drug / "with_llm" / name) for drug in drugs], ignore_index=True)
        for name in RUN_FILES
    }
    check_panels(frames["fold_metrics.csv"], config)
    predictions = frames["predictions.csv"]
    for drug in drugs:
        rows = predictions[predictions["method"].eq("mean") & predictions["drug"].eq(drug)]
        dna = rows[rows["arm"].eq("dna")].set_index("model_id")["fold"].sort_index()
        expression = rows[rows["arm"].eq("dna_expression")].set_index("model_id")["fold"].sort_index()
        if not dna.equals(expression):
            raise ValueError(f"{drug}: the DNA and expression test folds differ")
        if set(dna.index) != set(cohort(response[drug], blocks, ARMS["dna_expression"])):
            raise ValueError(f"{drug}: the run does not cover the full matched cohort")
        if set(dna) != set(range(1, config["outer_folds"] + 1)):
            raise ValueError(f"{drug}: incomplete outer folds")
    deltas = paired_deltas(predictions, models, config["seed"])
    combined.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(combined / name, index=False)
    for name in ("source_manifest.json", "treatments.csv", "ambiguous_symbols.csv"):
        (combined / name).write_bytes((data / name).read_bytes())
    (combined / "run_settings.json").write_text(json.dumps(manifests, indent=2) + "\n")
    summary, _ = evaluate_outputs(combined, final_analysis=True)
    deltas.to_csv(combined / "paired_comparisons.csv", index=False)
    lineage = deltas[deltas["method"].str.startswith("lineage_plus_")]
    lineage.to_csv(combined / "lineage_comparison.csv", index=False)
    if "erlotinib" in manifests:
        robustness(out, predictions, blocks, config, manifests["erlotinib"]["llm_revision"])
    if not lineage.empty:
        write_lineage_plot(combined, lineage)
    print(summary[summary["method"].isin(["mean", "lineage_mean", "llm_pairs", "all_eligible",
                                          "statistical_same_candidate_pool", "lineage_plus_llm",
                                          "lineage_plus_statistical", "literature_expression"])]
          [["drug", "arm", "method", "n_oof", "oof_r2", "oof_rmse", "median_input_features"]]
          .round(4).to_string(index=False), flush=True)


def write_lineage_plot(out, lineage):
    rows = lineage[lineage["reference"].eq("lineage_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3.3, .65 * rows["drug"].nunique() + 1.4)), sharex=True)
    labels = {"lineage_plus_llm": "Llama measurements", "lineage_plus_statistical": "Statistical selection"}
    for ax, (arm, title) in zip(axes, [("dna", "DNA"), ("dna_expression", "DNA + RNA")]):
        subset = rows[rows["arm"].eq(arm)]
        drugs = sorted(subset["drug"].unique())
        for idx, (method, label) in enumerate(labels.items()):
            points = subset[subset["method"].eq(method)].set_index("drug").reindex(drugs)
            positions = np.arange(len(drugs)) + (idx - .5) * .22
            ax.hlines(positions, points["delta_r2_low"], points["delta_r2_high"], color=COLORS[idx], lw=1)
            ax.scatter(points["delta_r2"], positions, color=COLORS[idx], s=24, label=label)
        ax.axvline(0, lw=1, color="#999")
        ax.set(yticks=np.arange(len(drugs)), yticklabels=drugs, title=title,
               xlabel="Change in out-of-fold R² vs. lineage alone")
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    save(fig, out, "lineage_comparison")
