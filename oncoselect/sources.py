"""Acquire public inputs and record their checksums."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

FIGSHARE = "https://api.figshare.com/v2/file/download/"
DEPMAP = "https://depmap.org/portal/download/all/?releasename=DepMap+Public+26Q3"
CATALOG = "https://depmap.org/portal/api/no-captcha/download/files"
SOURCES = {
    "response": ("Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv", FIGSHARE + "46630984"),
    "compounds": ("Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv", FIGSHARE + "46630981"),
    "model": ("Model.csv", None),
    "hotspot": ("OmicsSomaticMutationsMatrixHotspot.csv", None),
    "damaging": ("OmicsSomaticMutationsMatrixDamaging.csv", None),
    "copy_number": ("OmicsCNGeneWGS.csv", None),
    "expression": ("OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", None),
    "variants": ("OmicsSomaticMutations.csv", None),
    "annotations": ("Homo_sapiens.gene_info.gz", "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"),
    "crispr": ("elife-50223-supp1-v2.xlsx", "https://cdn.elifesciences.org/articles/50223/elife-50223-supp1-v2.xlsx"),
}
RELEASE_ALIASES = {
    "copy_number": ("OmicsCNGene.csv",),
}


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            if attempt:
                print(f"Retrying {path.name} ({attempt + 1}/3)", flush=True)
            params = {"download_attempt": time.time_ns()} if url.startswith(FIGSHARE) else None
            with requests.get(url, params=params, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError("Received a web page instead of a data file")
                with temporary.open("wb") as stream:
                    last_update = time.monotonic()
                    for block in response.iter_content(chunk_size=1 << 20):
                        stream.write(block)
                        if time.monotonic() - last_update >= 15:
                            print(f"{path.name}: {stream.tell() / (1 << 20):.0f} MiB received", flush=True)
                            last_update = time.monotonic()
            if not temporary.stat().st_size:
                raise ValueError("Received an empty file")
            temporary.replace(path)
            return
        except (requests.RequestException, ValueError) as exc:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Could not download {path.name} from {url}: {exc}") from exc
            time.sleep(2 ** attempt)


def paths(raw: Path, keys: list[str]) -> dict[str, Path]:
    resolved = {}
    missing = []
    for key in keys:
        names = (SOURCES[key][0], *RELEASE_ALIASES.get(key, ()))
        for name in names:
            candidates = [raw / name, raw / (name + ".gz")] if not name.endswith(".gz") else [raw / name]
            found = next((p for p in candidates if p.is_file() and p.stat().st_size), None)
            if found:
                resolved[key] = found
                break
        if key not in resolved:
            missing.append(" or ".join(names))
    if missing:
        raise FileNotFoundError(f"Missing in {raw}: {', '.join(missing)}. Download 26Q3 files from {DEPMAP} if needed.")
    return resolved


def fetch(raw: Path, keys: list[str]) -> None:
    import io
    import pandas as pd

    pending = []
    for key in keys:
        try:
            paths(raw, [key])
        except FileNotFoundError:
            filename, url = SOURCES[key]
            if url:
                print(f"Downloading {filename}", flush=True)
                download(url, raw / filename)
            else:
                pending.append(key)
    if not pending:
        return

    # The portal sometimes serves a browser verification page. The same files
    # can be downloaded from its normal download page and supplied locally.
    try:
        response = requests.get(CATALOG, timeout=(15, 30))
        response.raise_for_status()
        if response.text.lstrip().startswith("<"):
            raise ValueError("portal returned browser verification")
        table = pd.read_csv(io.StringIO(response.text), dtype=str).fillna("")
        release_col = next(c for c in table if c.casefold() in {"release", "releasename", "release_name"})
        file_col = next(c for c in table if c.casefold() in {"file", "filename", "file_name"})
        url_col = next(c for c in table if c.casefold() in {"url", "downloadurl", "download_url", "download link"})
        selected = table[table[release_col].str.contains(r"\b26Q3\b", case=False, regex=True)]
    except (requests.RequestException, ValueError, StopIteration) as exc:
        print(f"Automatic DepMap download unavailable ({exc}).", flush=True)
        paths(raw, pending)
        return
    for key in pending:
        for name in (SOURCES[key][0], *RELEASE_ALIASES.get(key, ())):
            urls = selected.loc[selected[file_col].eq(name), url_col].unique()
            if len(urls) == 1 and urls[0].startswith("https://"):
                print(f"Downloading {name}", flush=True)
                download(urls[0], raw / name)
                break
    paths(raw, pending)


def manifest(inputs: dict[str, Path], destination: Path) -> None:
    files = {}
    for key, path in inputs.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files[key] = {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}
    destination.write_text(json.dumps(files, indent=2) + "\n")
