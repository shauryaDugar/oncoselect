"""Prepare the independent HCC827 results and compute descriptive overlap."""

from pathlib import Path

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
