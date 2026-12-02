"""Prepare the independent HCC827 results and compute descriptive overlap."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .data import ARMS, load
from .sources import download, SOURCES

SHEETS = {"Negatively selected hits": ("sensitizing", "Q1", "RSA Down"),
          "Positively selected hits": ("resistance", "Q3", "RSA Up")}


def prepare_screen(raw: Path, out: Path) -> Path:
    name, url = SOURCES["crispr"]
    workbook = raw / name
    if not workbook.is_file():
        download(url, workbook)
    rows = []
    for sheet, (direction, z, rsa) in SHEETS.items():
        frame = pd.read_excel(workbook, sheet_name=sheet, header=1, usecols=["symbol", z, rsa])
        frame = frame.dropna(subset=["symbol"]).rename(columns={"symbol": "gene", z: "quartile_z", rsa: "rsa"})
        frame["gene"] = frame["gene"].str.upper().str.strip()
        rows.append(frame.assign(direction=direction))
    hits = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hcc827_published_hits.csv"
    hits.to_csv(path, index=False)
    return path


def overlap(data: Path, out: Path, features: Path | None, tested: Path | None = None,
            destination: Path | None = None):
    hits = pd.read_csv(out / "hcc827_published_hits.csv")
    if features is None:
        return
    _, _, blocks = load(data)
    selected = pd.read_csv(features)
    selected = selected[selected["drug"].eq("erlotinib") & selected["method"].isin(
        ["llm_pairs", "llm_same_genes_all_measurements", "statistical_matched_columns",
         "statistical_same_candidate_pool"]
    )]
    tested_genes = None
    if tested:
        tested_genes = set(pd.read_csv(tested)["gene"].dropna().str.strip().str.upper())
        if not set(hits["gene"]) <= tested_genes or len(tested_genes) <= len(set(hits["gene"])):
            raise ValueError("The tested-gene CSV must contain the actual screen background, including all published hits")
    rows = []
    for (arm, method, fold), subset in selected.groupby(["arm", "method", "fold"]):
        measured = set().union(*(set(blocks[m].columns) for m in ARMS[arm]))
        universe = measured & tested_genes if tested_genes is not None else None
        genes = set(subset["gene"])
        for direction, screen in hits.groupby("direction"):
            hit_genes = set(screen["gene"])
            shared = genes & hit_genes
            row = {"arm": arm, "method": method, "fold": fold, "direction": direction,
                   "selected_genes": len(genes), "published_hits": len(hit_genes),
                   "overlap": len(shared), "shared_genes": ";".join(sorted(shared)),
                   "background_status": "tested list supplied" if universe is not None else "tested list unavailable"}
            if universe:
                n, k = len(genes & universe), len(hit_genes & universe)
                expected = n * k / len(universe)
                row.update(background_genes=len(universe), selected_tested=n, hits_in_background=k,
                           expected=expected, fold_enrichment=len(shared) / expected if expected else None,
                           nominal_p=hypergeom.sf(len(shared) - 1, len(universe), k, n) if n and k else None)
            rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(destination or out / "erlotinib_overlap.csv", index=False)


def final_overlap(data, screen, run, config, tested=None):
    """Compare final erlotinib panels at both published knockout hit thresholds."""
    from .evaluate import eligible

    features = pd.read_csv(run / "selected_features.csv")
    statistical = ("statistical_matched_columns", "statistical_same_candidate_pool")
    random = ("random_matched_genes_", "random_same_candidate_pool_")
    methods = features["method"].isin(("llm_pairs", "llm_same_genes_all_measurements", *statistical))
    selected = features[features["drug"].eq("erlotinib") & (methods | features["method"].str.startswith(random))]
    if selected.empty:
        raise ValueError("Run final-evaluate for erlotinib before final-crispr")

    hits = pd.read_csv(screen / "hcc827_published_hits.csv")
    thresholds = {}
    for direction, rows in hits.groupby("direction"):
        z = rows["quartile_z"].le(-1) if direction == "sensitizing" else rows["quartile_z"].ge(1)
        for label, rsa in [("broad", -3), ("stringent", -4)]:
            thresholds[(direction, label)] = set(rows.loc[z & rows["rsa"].le(rsa), "gene"])
    expected = {("sensitizing", "broad"): 122, ("resistance", "broad"): 171,
                ("sensitizing", "stringent"): 35, ("resistance", "stringent"): 47}
    if {key: len(value) for key, value in thresholds.items()} != expected:
        raise ValueError("The workbook does not reproduce the published HCC827 hit counts")

    tested_genes = None
    if tested is not None:
        tested_genes = set(pd.read_csv(tested)["gene"].dropna().str.strip().str.upper()) - {""}
        all_hits = set().union(*thresholds.values())
        if not all_hits < tested_genes:
            raise ValueError("Supply the verified full tested-gene list, including all published hits")
        _, _, blocks = load(data)
        predictions = pd.read_csv(run / "predictions.csv")
        splits = predictions[predictions["drug"].eq("erlotinib") & predictions["method"].eq("mean")]
        shortlist = set(config["drugs"]["erlotinib"]["genes"].split())

    records = []
    for (arm, fold), frame in selected.groupby(["arm", "fold"]):
        universe = set()
        if tested_genes is not None:
            ids = sorted(splits.loc[splits["arm"].eq(arm) & splits["fold"].ne(fold), "model_id"])
            columns = [(gene, modality) for modality in ARMS[arm] for gene in blocks[modality].columns]
            train = np.concatenate([blocks[modality].loc[ids].to_numpy() for modality in ARMS[arm]], axis=1)
            universe = {columns[i][0] for i in eligible(train, columns, config)} & tested_genes
        for method, panels in frame.groupby("method"):
            genes = set(panels["gene"])
            restricted = method in {"llm_pairs", "llm_same_genes_all_measurements", statistical[1]} or \
                method.startswith(random[1])
            background = universe & shortlist if tested_genes is not None and restricted else universe
            for (direction, threshold), hit_genes in thresholds.items():
                shared = genes & hit_genes
                row = {
                    "arm": arm, "fold": fold, "method": method, "threshold": threshold, "direction": direction,
                    "panel_genes": len(genes), "published_hits": len(hit_genes), "overlap": len(shared),
                    "shared_genes": ";".join(sorted(shared)),
                    "background": ("eligible shortlist and tested" if restricted else "eligible and tested")
                    if tested_genes is not None else "tested list unavailable",
                    "background_genes": None, "panel_genes_tested": None, "hits_in_background": None,
                    "expected_overlap": None, "fold_enrichment": None, "nominal_p_uniform_genes": None,
                }
                if background:
                    n, k = len(genes & background), len(hit_genes & background)
                    expected_overlap = n * k / len(background)
                    row.update(background_genes=len(background), panel_genes_tested=n, hits_in_background=k,
                               expected_overlap=expected_overlap,
                               fold_enrichment=len(shared) / expected_overlap if expected_overlap else None,
                               nominal_p_uniform_genes=hypergeom.sf(len(shared) - 1, len(background), k, n)
                               if n and k else None)
                records.append(row)
    detailed = pd.DataFrame(records)
    detailed.to_csv(screen / "erlotinib_overlap_by_fold.csv", index=False)
    keys = ["arm", "threshold", "direction", "method"]
    summary = detailed.groupby(keys)["overlap"].agg(folds="size", median="median", minimum="min",
                                                    maximum="max").reset_index()
    summary.to_csv(screen / "erlotinib_overlap_summary.csv", index=False)
    comparisons = []
    for (arm, threshold, direction), rows in summary.groupby(keys[:3]):
        llm = rows.loc[rows["method"].eq("llm_pairs"), "median"].item()
        for family in random:
            draws = rows.loc[rows["method"].str.startswith(family), "median"]
            comparisons.append({"arm": arm, "threshold": threshold, "direction": direction,
                                "random_family": family.rstrip("_"), "llm_median_overlap": llm,
                                "median_random_overlap": draws.median(), "draws": len(draws),
                                "draws_at_least_llm": int(draws.ge(llm).sum())})
    pd.DataFrame(comparisons).to_csv(screen / "erlotinib_random_overlap.csv", index=False)
    print(summary[summary["method"].eq("llm_pairs")].to_string(index=False), flush=True)
