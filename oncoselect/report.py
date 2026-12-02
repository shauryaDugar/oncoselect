"""Generate exploratory plots and summarize experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .data import ARMS, DNA, OMICS, cohort, load
from .evaluate import prepared, scores

COLORS = ["#345b8a", "#d26446", "#328173", "#a46c9c", "#a38034", "#547788", "#aa675c", "#6c6c6c"]


def save(fig, out, name):
    fig.tight_layout(rect=(0, .035, 1, 1) if name == "predictive_performance" else None)
    for ext in ["png", "svg"]:
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def axes_grid(count):
    fig, axes = plt.subplots((count + 1) // 2, min(count, 2), squeeze=False,
                             figsize=(8.3 if count > 1 else 4.8, 3 * ((count + 1) // 2)))
    for ax in axes.ravel()[count:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def eda(data: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    response, models, blocks = load(data)
    records, coverage, features = [], [], []
    fig, axes = axes_grid(len(response.columns))
    for ax, (drug, y) in zip(axes, response.items()):
        print(f"Summarizing {drug}", flush=True)
        dna_ids = cohort(y, blocks, DNA)
        matched = cohort(y, blocks, OMICS)
        all_y, used_y = y.dropna(), y.loc[matched]
        records.append({
            "drug": drug, "prism_n": len(all_y), "dna_n": len(dna_ids), "matched_n": len(matched),
            "prism_sd": all_y.std(), "prism_p90_minus_p10": all_y.quantile(.9) - all_y.quantile(.1),
            "matched_sd": used_y.std(), "matched_median": used_y.median(),
            "matched_p10": used_y.quantile(.1), "matched_p90": used_y.quantile(.9),
            "lineages": models.loc[matched, "lineage"].nunique(),
            "known_patient_ids": models.loc[matched, "patient_id"].notna().sum(),
        })
        for modality, matrix in blocks.items():
            block = matrix.loc[matched]
            values = block.to_numpy()
            missing = np.isnan(values)
            coverage.append({"drug": drug, "measurement": modality, "n_profiles": len(cohort(y, blocks, (modality,))),
                             "n_genes": block.shape[1], "missing_fraction": missing.mean() if values.size else np.nan,
                             "genes_all_missing": int(missing.all(axis=0).sum()),
                             "dna_cohort_missing_fraction": matrix.reindex(dna_ids).isna().to_numpy().mean()
                             if modality in DNA else np.nan})
            # Array masking avoids a row/gene MultiIndex for millions of entries.
            observed = values[~missing]
            probabilities = [.05, .25, .5, .75, .95]
            quantiles = np.quantile(observed, probabilities) if observed.size else [np.nan] * len(probabilities)
            features.append({"drug": drug, "measurement": modality, "nonmissing_values": len(observed),
                             "median_gene_missing_fraction": np.median(missing.mean(axis=0)) if values.size else np.nan,
                             "zero_fraction": (observed == 0).mean() if observed.size else np.nan,
                             **{f"p{int(p * 100):02d}": q for p, q in zip(probabilities, quantiles)}})
        bins = np.histogram_bin_edges(all_y, bins=26)
        ax.hist(all_y, bins=bins, color="#d8e2ec", label=f"PRISM (n={len(all_y)})")
        ax.hist(used_y, bins=bins, color=COLORS[0], alpha=.85, label=f"Matched (n={len(used_y)})")
        ax.set(title=drug.capitalize(), xlabel="Viability log₂ fold change", ylabel="Cell lines")
        ax.legend(frameon=False, fontsize=8)
    save(fig, out, "response_distributions")
    pd.DataFrame(records).to_csv(out / "cohort_summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "modality_coverage.csv", index=False)
    pd.DataFrame(features).to_csv(out / "feature_distributions.csv", index=False)

    coverage_frame = pd.DataFrame(coverage)
    pivot = coverage_frame.pivot(index="drug", columns="measurement", values="missing_fraction")
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    (pivot.loc[:, list(OMICS)] * 100).plot.bar(ax=ax, color=COLORS[:4], rot=0, width=.72)
    ax.set(xlabel="", ylabel="Missing entries (%)")
    ax.legend(title="Measurement", frameon=False, ncol=2, fontsize=8)
    save(fig, out, "missingness")

    ids = sorted(set().union(*(set(cohort(y, blocks, OMICS)) for _, y in response.items())))
    fig, axes = axes_grid(len(OMICS))
    rng = np.random.default_rng(41)
    for ax, modality, label in zip(axes, OMICS, ["Hotspot mutation", "Damaging mutation",
                                                  "Relative copy number", "RNA expression"]):
        values = blocks[modality].loc[ids].to_numpy().ravel()
        values = values[np.isfinite(values)]
        if modality in {"hotspot", "damaging"}:
            codes, counts = np.unique(values, return_counts=True)
            ax.bar(codes, counts, color=COLORS[0])
            ax.set_yscale("log")
            ax.set(xticks=codes, xlabel="DepMap mutation summary", ylabel="Observed entries (log scale)")
        elif len(values):
            if len(values) > 100_000:
                values = rng.choice(values, size=100_000, replace=False)
            ax.hist(values, bins=45, color=COLORS[0])
            ax.set(xlabel="log₂(TPM + 1)" if modality == "expression" else "Released copy-number value",
                   ylabel="Sampled entries")
        ax.set_title(label)
    save(fig, out, "feature_distributions")

    # Exploratory PCA only. This imputation, variance filter, and PCA never
    # enter any model or fold selection.
    x = blocks["expression"].loc[ids]
    if len(ids) >= 3:
        keep = x.columns[(x.notna().mean() >= .8) & (x.std() > 1e-8)]
        top = x[keep].var().nlargest(1000).index
        if len(top) >= 2:
            x, _ = prepared(x[top].to_numpy(), x[top].to_numpy())
            with threadpool_limits(limits=1):
                pca = PCA(n_components=2, svd_solver="randomized", random_state=41)
                coords = pca.fit_transform(x)
            lineage = models.loc[ids, "lineage"].fillna("Unknown")
            largest = lineage.value_counts().head(6).index
            labels = lineage.where(lineage.isin(largest), "Other")
            pd.DataFrame({"model_id": ids, "lineage": lineage.to_numpy(),
                          "pc1": coords[:, 0], "pc2": coords[:, 1]}).to_csv(out / "expression_pca.csv", index=False)
            fig, ax = plt.subplots(figsize=(6, 4))
            for label, color in zip(sorted(labels.unique()), COLORS):
                flag = labels.eq(label).to_numpy()
                ax.scatter(coords[flag, 0], coords[flag, 1], s=13, alpha=.7, label=label, color=color, linewidths=0)
            ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                   ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", title="Baseline expression by cancer lineage")
            ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")
            save(fig, out, "expression_pca")
            (out / "pca_metadata.json").write_text(json.dumps({"n_models": len(ids), "n_genes": len(top),
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist()}, indent=2) + "\n")

    if "erlotinib" in response:
        y = response["erlotinib"]
        ids = cohort(y, blocks, OMICS)
        egfr = models.loc[ids, ["lineage", "cell_line"]].copy()
        egfr["response_lfc"] = y.loc[ids]
        for modality, matrix in blocks.items():
            if "EGFR" in matrix:
                egfr[modality] = matrix.loc[ids, "EGFR"]
        egfr.index.name = "model_id"
        if "hotspot" in egfr:
            egfr["hotspot_group"] = np.where(egfr["hotspot"].isna(), "missing",
                                            np.where(egfr["hotspot"] > 0, "positive", "zero"))
            egfr.groupby(["hotspot_group"]).agg(n=("response_lfc", "size"),
                median_lfc=("response_lfc", "median"), sd_lfc=("response_lfc", "std")
                ).to_csv(out / "erlotinib_egfr_summary.csv")
            fig, ax = plt.subplots(figsize=(5.7, 3.5))
            rng = np.random.default_rng(41)
            for i, label in enumerate(["zero", "positive", "missing"]):
                vals = egfr.loc[egfr["hotspot_group"].eq(label), "response_lfc"].to_numpy()
                if len(vals):
                    ax.scatter(rng.normal(i, .07, len(vals)), vals, s=11, alpha=.55, color=COLORS[i])
                    ax.hlines(np.median(vals), i-.19, i+.19, linewidth=2, color="#222")
                ax.text(i, 1.02, f"n={len(vals)}", transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=9)
            ax.set(xticks=[0, 1, 2], xticklabels=["Zero call", "Positive call", "Missing"],
                   xlabel="DepMap EGFR hotspot summary", ylabel="Erlotinib viability log₂ fold change")
            save(fig, out, "erlotinib_egfr")
        egfr.to_csv(out / "erlotinib_egfr_models.csv")
    return pd.DataFrame(records)


def evaluate_outputs(run: Path, *, final_analysis=False):
    folds = pd.read_csv(run / "fold_metrics.csv")
    predictions = pd.read_csv(run / "predictions.csv")
    summary = []

    def median_observed(values):
        values = values.dropna()
        return values.median() if len(values) else np.nan

    for (drug, arm, method), rows in predictions.groupby(["drug", "arm", "method"]):
        fold = folds[(folds["drug"] == drug) & (folds["arm"] == arm) & (folds["method"] == method)]
        perf = scores(rows["observed"].to_numpy(), rows["predicted"].to_numpy())
        summary.append({
            "drug": drug, "arm": arm, "method": method, "n_oof": len(rows), "n_folds": len(fold),
            "oof_r2": perf["r2"], "oof_rmse": perf["rmse"],
            "fold_r2_mean": fold["r2"].mean(), "fold_r2_sd": fold["r2"].std(),
            "fold_rmse_mean": fold["rmse"].mean(), "fold_rmse_sd": fold["rmse"].std(),
            "median_genes": fold["n_genes"].median(), "median_input_features": fold["n_features"].median(),
            "median_nonzero_coefficients": median_observed(fold["n_nonzero"]),
            "nonconverged_outer_fits": int(fold["converged"].eq(False).sum()),
            "inner_grid_failures": int(fold["inner_grid_failed"].eq(True).sum())
        })
    table = pd.DataFrame(summary)
    table.to_csv(run / "model_summary.csv", index=False)
    matched = table[table["method"].str.startswith("random_")].copy()
    matched["control"] = matched["method"].str.replace(r"_\d+$", "", regex=True)
    rand = matched.groupby(["drug", "arm", "control"])["oof_r2"].agg(
        draws="count", median="median", p10=lambda s: s.quantile(.1), p90=lambda s: s.quantile(.9)
    ).reset_index()
    rand.to_csv(run / "random_calibration.csv", index=False)
    pair_comparisons = []
    for result in table[table["method"].eq("llm_pairs")].itertuples():
        controls = matched[matched["drug"].eq(result.drug) & matched["arm"].eq(result.arm)]
        for name, rows in controls.groupby("control"):
            pair_comparisons.append({
                "drug": result.drug, "arm": result.arm, "random_control": name,
                "llm_oof_r2": result.oof_r2, "median_random_oof_r2": rows["oof_r2"].median(),
                "draws_below_llm": int(rows["oof_r2"].lt(result.oof_r2).sum()), "draws": len(rows)
            })
    if pair_comparisons:
        pd.DataFrame(pair_comparisons).to_csv(run / "llm_random_comparison.csv", index=False)
    regular = table[~table["method"].str.startswith("random_")]
    columns = ["oof_r2", "oof_rmse"]
    dna = regular[regular["arm"].eq("dna")].set_index(["drug", "method"])[columns]
    expression = regular[regular["arm"].eq("dna_expression")].set_index(["drug", "method"])[columns]
    (expression - dna).add_prefix("expression_minus_dna_").to_csv(run / "paired_expression_delta.csv")

    names = ["mean", "lineage_mean", "egfr_hotspot_mean", "all_eligible",
             "statistical_matched_columns", "llm_same_genes_all_measurements", "llm_pairs"]
    labels = ["Mean", "Lineage", "EGFR hotspot", "All eligible", "Statistical", "LLM genes", "LLM pairs"]
    if final_analysis:
        names = ["mean", "lineage_mean", "all_eligible", "statistical_matched_columns",
                 "statistical_same_candidate_pool", "llm_same_genes_all_measurements", "llm_pairs"]
        labels = ["Mean", "Lineage", "All eligible", "Statistical", "Statistical (same list)",
                  "LLM genes", "LLM pairs"]
    used = [(method, label) for method, label in zip(names, labels) if method in set(regular["method"])]
    names, labels = map(list, zip(*used))
    fig, axes = axes_grid(table["drug"].nunique())
    for ax, (drug, rows) in zip(axes, regular.groupby("drug")):
        for i, arm in enumerate(ARMS):
            values = rows[rows["arm"].eq(arm)].set_index("method")["oof_r2"].reindex(names)
            xs = np.arange(len(names)) + (i-.5)*.25
            ax.scatter(xs, values, color=COLORS[i], s=23, zorder=3,
                       label=["DNA", "DNA + expression"][i])
            info = rand[(rand["drug"] == drug) & (rand["arm"] == arm) &
                        rand["control"].eq("random_matched_genes")]
            if not info.empty:
                r = info.iloc[0]
                ax.vlines(len(names)+(i-.5)*.25, r.p10, r.p90, color=COLORS[i], linewidth=2)
                ax.scatter(len(names)+(i-.5)*.25, r["median"], color=COLORS[i], s=23, zorder=3)
        ax.axhline(0, lw=1, color="#999", zorder=0)
        ax.set(title=drug.capitalize(), ylabel="Out-of-fold R²", xticks=range(len(names)+1),
               xticklabels=labels + ["Random"])
        ax.tick_params(axis="x", labelrotation=43, labelsize=8)
        ax.legend(frameon=False, fontsize=8)
    fig.text(.5, .005, "Random shows the median and 10th–90th percentile across matched gene panels.",
             ha="center", fontsize=8, color="#555")
    save(fig, run, "predictive_performance")
    return table, rand


def report(data: Path, out: Path):
    eda_out = out / "eda"
    cohorts = pd.read_csv(eda_out / "cohort_summary.csv")
    lines = ["# Analysis summary", "", "## Dataset coverage", "",
             "| Drug | PRISM lines | DNA overlap | DNA + expression overlap | Matched response SD |",
             "|---|---:|---:|---:|---:|"]
    lines += [f"| {r.drug} | {r.prism_n} | {r.dna_n} | {r.matched_n} | {r.matched_sd:.3g} |"
              for r in cohorts.itertuples()]
    lines += [""]
    for name in ["baseline", "with_llm"]:
        run = out / name
        if not (run / "predictions.csv").exists():
            continue
        table, rand = evaluate_outputs(run)
        lines += [f"## Evaluation results ({name})", ""]
        settings = run / "run_settings.json"
        if settings.exists():
            runtime = json.loads(settings.read_text())
            if runtime.get("llm_model"):
                lines += [f"Feature nominations used `{runtime['llm_model']}` "
                          f"(revision `{runtime['llm_revision']}`), in 4-bit "
                          f"{runtime['llm_quantization']} at temperature {runtime['llm_temperature']} "
                          f"with seeds {', '.join(map(str, runtime['llm_seeds']))}.", ""]
            if runtime.get("quick"):
                outer_folds = runtime["config"]["outer_folds"]
                lines += [f"Quick baseline run with {outer_folds} outer folds, two inner folds, "
                          "three penalty settings, and three random draws per drug and input set. "
                          "Treat the random range as preliminary.", ""]
        lines += [
                  "| Drug | Inputs | Method | OOF R² | OOF RMSE | Median genes | Median input columns | Median nonzero |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in table[~table["method"].str.startswith("random_")].itertuples():
            lines.append(f"| {r.drug} | {r.arm} | {r.method} | {r.oof_r2:.3g} | {r.oof_rmse:.3g} | "
                         f"{r.median_genes:g} | {r.median_input_features:g} | {r.median_nonzero_coefficients:g} |")
        lines += ["", "Random-set R² is summarized across draws. Its 10th–90th percentile is descriptive.",
                  "", "| Drug | Inputs | Random control | Draws | Median R² | 10th–90th percentile |",
                  "|---|---|---|---:|---:|---:|"]
        lines += [f"| {r.drug} | {r.arm} | {r.control} | {r.draws} | {r.median:.3g} | {r.p10:.3g} to {r.p90:.3g} |"
                  for r in rand.itertuples()]
        lines += ["", f"See `{name}/fold_metrics.csv` for fold variation and convergence. "
                  f"See `{name}/paired_expression_delta.csv` for differences on the same outer splits.", ""]
    (out / "analysis_summary.md").write_text("\n".join(lines) + "\n")
    for filename in ["source_manifest.json", "treatments.csv", "ambiguous_symbols.csv"]:
        (out / filename).write_bytes((data / filename).read_bytes())
