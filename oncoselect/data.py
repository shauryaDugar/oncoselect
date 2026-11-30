"""Join released matrices on ACH model IDs and preserve missing measurements."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import manifest, paths

DNA = ("hotspot", "damaging", "copy_number")
OMICS = (*DNA, "expression")
ARMS = {"dna": DNA, "dna_expression": OMICS}
MODES = ("response", "compounds", "model", *OMICS)
GENE_HEADER = re.compile(r"(.+?)\s+\((\d+|ENSG\d+(?:\.\d+)?)\)$", re.I)


def true_mask(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold().isin({"true", "t", "1", "1.0", "yes"})


def get_column(frame: pd.DataFrame, *names: str) -> str | None:
    normal = lambda value: re.sub(r"[^a-z0-9]", "", value.casefold())
    columns = {normal(column): column for column in frame.columns}
    return next((columns[normal(name)] for name in names if normal(name) in columns), None)


def read_matrix(path: Path, ids: set[str]) -> tuple[pd.DataFrame, list[dict]]:
    header = pd.read_csv(path, nrows=0).columns
    model_col = get_column(pd.DataFrame(columns=header), "ModelID", "DepMap_ID") or header[0]
    default_col = get_column(pd.DataFrame(columns=header), "IsDefaultEntryForModel", "IsDefaultEntryModel")
    symbols = {}
    excluded = []
    for column in header:
        match = GENE_HEADER.fullmatch(column)
        if match:
            symbols[column] = match[1].upper().strip()
    if not symbols:
        raise ValueError(f"No annotated gene headers found in {path.name}; first headers: {list(header[:8])}")
    for symbol, count in sorted(Counter(symbols.values()).items()):
        if count == 1:
            continue
        excluded.append({"source": path.name, "gene": symbol, "reason": "ambiguous duplicate symbol"})
    duplicates = {row["gene"] for row in excluded}
    symbols = {key: value for key, value in symbols.items() if value not in duplicates}
    metadata = [model_col] + ([default_col] if default_col else [])
    parts = []
    for chunk in pd.read_csv(path, usecols=[*metadata, *symbols], chunksize=128,
                             dtype={column: np.float32 for column in symbols}):
        chunk = chunk[chunk[model_col].isin(ids)]
        if default_col:
            chunk = chunk[true_mask(chunk[default_col])]
        parts.append(chunk.drop(columns=[default_col] if default_col else []))
    result = pd.concat(parts, ignore_index=True).set_index(model_col)
    if result.empty:
        raise ValueError(f"No default ACH profiles matched in {path.name}; check the release and identifier fields")
    if result.index.has_duplicates:
        raise ValueError(f"Multiple default profiles per ACH ID in {path.name}; inspect the release metadata")
    result = result.rename(columns=symbols).replace([np.inf, -np.inf], np.nan)
    result.index.name = "model_id"
    return result, excluded


def read_responses(raw_files: dict[str, Path], config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    compounds = pd.read_csv(raw_files["compounds"], dtype={"IDs": str})
    matrix = pd.read_csv(raw_files["response"], index_col=0)
    ids = matrix.columns[matrix.columns.str.fullmatch(r"ACH-\d+")]
    outcomes, treatment = {}, []
    for drug, spec in config["drugs"].items():
        match = compounds[compounds["IDs"].eq(spec["id"])]
        if len(match) != 1 or (matrix.index == spec["id"]).sum() != 1:
            raise ValueError(f"Expected one treatment and response row for {drug}: {spec['id']}")
        row = match.iloc[0]
        if row["screen"] != "REP.PRIMARY" or float(row["dose"]) != 2.5:
            raise ValueError(f"Unexpected assay condition for {drug}: {row['screen']} at {row['dose']} µM")
        if str(row["Drug.Name"]).casefold() != drug:
            raise ValueError(f"Compound ID for {drug} matched {row['Drug.Name']}")
        outcomes[drug] = pd.to_numeric(matrix.loc[spec["id"], ids], errors="raise")
        treatment.append({"drug": drug, "compound_id": spec["id"], "screen": row["screen"],
                          "dose_um": row["dose"], "prism_target": row.get("repurposing_target"),
                          "prism_moa": row.get("MOA")})
    response = pd.DataFrame(outcomes).replace([np.inf, -np.inf], np.nan).dropna(how="all")
    response.index.name = "model_id"
    return response.sort_index(), pd.DataFrame(treatment)


def read_models(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype=str)
    keys = {
        "model_id": ("ModelID", "DepMap_ID"),
        "lineage": ("OncotreeLineage", "lineage"),
        "patient_id": ("PatientID",),
        "cell_line": ("CellLineName", "StrippedCellLineName"),
    }
    meta = pd.DataFrame({key: data[col] if (col := get_column(data, *names)) else pd.NA
                         for key, names in keys.items()})
    if meta["model_id"].isna().all() or meta["lineage"].isna().all():
        raise ValueError(f"{path.name} needs ModelID and lineage")
    meta = meta.dropna(subset=["model_id"]).set_index("model_id", verify_integrity=True)
    meta["patient_id"] = meta["patient_id"].str.strip() if meta["patient_id"].notna().any() else meta["patient_id"]
    meta["patient_id"] = meta["patient_id"].replace(
        r"(?i)^(?:|nan|none|unknown|not available|n/?a|unspecified|not reported|[-.]+)$", pd.NA, regex=True
    )
    return meta


def prepare(raw: Path, data: Path, config: dict) -> None:
    files = paths(raw, list(MODES))
    data.mkdir(parents=True, exist_ok=True)
    response, treatment = read_responses(files, config)
    response.to_csv(data / "response.csv")
    treatment.to_csv(data / "treatments.csv", index=False)
    read_models(files["model"]).reindex(response.index).to_csv(data / "models.csv")
    excludes = []
    for modality in OMICS:
        print(f"Reading {modality}", flush=True)
        matrix, dropped = read_matrix(files[modality], set(response.index))
        excludes.extend(dropped)
        np.savez_compressed(data / f"{modality}.npz", values=matrix.to_numpy(dtype=np.float32),
                            ids=matrix.index.to_numpy(dtype=str), genes=matrix.columns.to_numpy(dtype=str))
    pd.DataFrame(excludes, columns=["source", "gene", "reason"]).to_csv(data / "ambiguous_symbols.csv", index=False)
    print("Recording source checksums; this reads the input files again.", flush=True)
    manifest(files, data / "source_manifest.json")
    (data / "preparation_config.json").write_text(json.dumps(config["drugs"], indent=2) + "\n")


def load(data: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    response = pd.read_csv(data / "response.csv", index_col=0)
    models = pd.read_csv(data / "models.csv", index_col=0, dtype=str)
    blocks = {}
    for modality in OMICS:
        with np.load(data / f"{modality}.npz", allow_pickle=False) as block:
            blocks[modality] = pd.DataFrame(block["values"], index=block["ids"], columns=block["genes"])
    return response, models, blocks


def cohort(response: pd.Series, blocks: dict[str, pd.DataFrame], modalities: tuple[str, ...]) -> pd.Index:
    ids = response.dropna().index
    for modality in modalities:
        block = blocks[modality]
        ids = ids.intersection(block.index[block.notna().any(axis=1)], sort=False)
    return ids.sort_values()


def egfr_variants(variants: Path, data: Path, out: Path) -> None:
    """Export the released EGFR variant annotations for matched erlotinib lines."""
    response, models, blocks = load(data)
    ids = cohort(response["erlotinib"], blocks, OMICS)
    header = pd.read_csv(variants, nrows=0)
    required = {"ModelID", "HugoSymbol", "ProteinChange"}
    if not required <= set(header):
        raise ValueError(f"{variants.name} must contain {', '.join(sorted(required))}")
    useful = [c for c in ["ModelID", "HugoSymbol", "ProteinChange", "DNAChange", "Hotspot",
                           "LikelyLoF", "Exon", "Chrom", "Pos", "Ref", "Alt"] if c in header]
    rows = []
    for batch, chunk in enumerate(pd.read_csv(variants, usecols=useful, dtype=str, chunksize=200000), 1):
        subset = chunk[chunk["HugoSymbol"].eq("EGFR") & chunk["ModelID"].isin(ids)]
        if not subset.empty:
            rows.append(subset)
        if batch % 5 == 0:
            print(f"Scanned {batch * 200000:,} variant rows", flush=True)
    result = pd.concat(rows, ignore_index=True).drop_duplicates() if rows else pd.DataFrame(columns=useful)
    result["cell_line"] = result["ModelID"].map(models["cell_line"])
    result["viability_lfc"] = result["ModelID"].map(response["erlotinib"])
    hotspot = blocks["hotspot"].get("EGFR")
    if hotspot is not None:
        result["matrix_hotspot"] = result["ModelID"].map(hotspot)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "erlotinib_egfr_variants.csv", index=False)
    manifest({"variants": variants}, out / "egfr_variant_source.json")
