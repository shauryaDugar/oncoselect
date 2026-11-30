"""Build the uploadable code-only archive and reproducible notebook entry points."""

from pathlib import Path
import json
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = '''from pathlib import Path
from zipfile import ZipFile
import os
import subprocess
import sys
from time import perf_counter

KAGGLE = Path("/kaggle/working").is_dir()
COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
WORK = Path("/kaggle/working" if KAGGLE else "/content" if COLAB else ".").resolve()
ROOT = WORK / "oncoselect"
CLOUD_ZIP = None  # Set to a mounted archive path if automatic discovery misses it.

if CLOUD_ZIP or not (ROOT / "oncoselect/__main__.py").exists():
    candidates = ([Path(CLOUD_ZIP)] if CLOUD_ZIP else
                  list(WORK.glob("oncoselect-cloud.zip")) +
                  (list(Path("/kaggle/input").rglob("oncoselect-cloud.zip")) if KAGGLE else []))
    if not candidates and COLAB:
        from google.colab import files
        print("Upload oncoselect-cloud.zip from the project folder.")
        candidates = [Path(name) for name in files.upload() if name == "oncoselect-cloud.zip"]
    if len(candidates) != 1:
        raise ValueError("Attach one oncoselect-cloud.zip or set CLOUD_ZIP to its path.")
    with ZipFile(candidates[0]) as archive:
        archive.extractall(ROOT)
os.chdir(ROOT)

def run(*args):
    start = perf_counter()
    print(f"Starting {args[0]}…", flush=True)
    subprocess.run([sys.executable, "-m", "oncoselect", *map(str, args)], check=True)
    print(f"Finished {args[0]} in {(perf_counter() - start) / 60:.1f} min", flush=True)

def install(filename):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", filename], check=True)

install("requirements.txt")
'''

CPU_CONFIG = '''# Put the 26Q3 CSVs here, or point to a Colab Drive/Kaggle Dataset directory.
# In Colab, use drive.mount("/content/drive") before setting a Drive path.
OMICS_DIR = None
BASELINE_DRUGS = []  # Empty runs all four. Use ["erlotinib"] for an initial check.
RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/interim"
RAW.mkdir(parents=True, exist_ok=True)
if OMICS_DIR:
    for path in Path(OMICS_DIR).iterdir():
        if path.is_file() and (path.name.endswith((".csv", ".csv.gz", ".xlsx", ".gene_info.gz"))):
            target = RAW / path.name
            if not target.exists():
                target.symlink_to(path.resolve())
COMMON = ["--raw", RAW, "--data", DATA, "--out", OUT]
BASELINE_ARGS = ["--drugs", *BASELINE_DRUGS] if BASELINE_DRUGS else []
'''

CPU_BUNDLE = '''from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

handoff = WORK / "oncoselect-handoff.zip"
with ZipFile(handoff, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
    for folder in [DATA, OUT / "eda", OUT / "baseline", OUT / "crispr"]:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))
    workbook = RAW / "elife-50223-supp1-v2.xlsx"
    if workbook.is_file():
        archive.write(workbook, workbook.relative_to(ROOT))
    for name in ["prompts.json", "annotation_manifest.json"]:
        path = OUT / "llm" / name
        if path.is_file():
            archive.write(path, path.relative_to(ROOT))
results = Path(str(OUT) + "-results.zip")
print("Baseline evidence:", results)
print("Optional GPU handoff:", handoff)
# Kaggle: save a notebook version and use the Output pane.
# Colab: click the folder icon, refresh, and download both ZIPs.
# Or uncomment and run one at a time:
# from google.colab import files
# files.download(str(results))
# files.download(str(handoff))
'''

GPU_CONFIG = '''from io import BytesIO
from zipfile import BadZipFile

RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/interim"
HANDOFF = None  # Optional absolute path to oncoselect-handoff.zip.
DRUGS = ["erlotinib"]  # Set to [] for all four drugs.
MODEL_REVISION = "main"  # Use the recorded commit for an exact rerun.

if HANDOFF or not (OUT / "llm/prompts.json").is_file():
    options = ([Path(HANDOFF)] if HANDOFF else
               list(WORK.glob("oncoselect-handoff.zip")) +
               (list(Path("/kaggle/input").rglob("oncoselect-handoff.zip")) if KAGGLE else []))
    if not options:
        raise FileNotFoundError("Place oncoselect-handoff.zip in the workspace or set HANDOFF.")
    if len(options) != 1:
        raise ValueError("Set HANDOFF to the intended archive path.")
    handoff = options[0]
    if not handoff.is_file():
        raise FileNotFoundError(f"Handoff ZIP not found at {handoff}. Check the upload or HANDOFF path.")
    try:
        contents = handoff.read_bytes()
    except OSError as exc:
        raise OSError(f"Could not read {handoff}. Try the ZIP at its mounted Drive path.") from exc
    try:
        with ZipFile(BytesIO(contents)) as archive:
            if any(member.header_offset < 0 for member in archive.infolist()):
                raise BadZipFile("The beginning of the ZIP is missing")
            if "outputs/interim/llm/prompts.json" not in archive.namelist():
                raise ValueError(f"{handoff} is missing the LLM prompts. Select oncoselect-handoff.zip.")
            damaged = archive.testzip()
            if damaged:
                raise BadZipFile(f"Corrupt member: {damaged}")
            archive.extractall(ROOT)
    except BadZipFile as exc:
        raise ValueError(
            f"{handoff} ({len(contents):,} bytes) failed ZIP validation: {exc}. "
            "If a direct Colab upload was incomplete, mount Drive and set HANDOFF to the original ZIP there."
        ) from exc
    del contents
COMMON = ["--raw", RAW, "--data", DATA, "--out", OUT]
DRUG_ARGS = ["--drugs", *DRUGS] if DRUGS else []
'''

GPU_RUN = '''import getpass
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select a CUDA GPU accelerator and restart the runtime.")
if "HF_TOKEN" not in os.environ:
    if KAGGLE:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    elif COLAB:
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    else:
        os.environ["HF_TOKEN"] = getpass.getpass("Read-only Hugging Face token: ")
install("requirements-llm.txt")
run("llm", *COMMON, *DRUG_ARGS, "--revision", MODEL_REVISION)
'''

CPU = [
    ("markdown", "# OncoSelect · Baseline analysis\n\nRun on Colab or Kaggle with internet enabled. Upload or attach **oncoselect-cloud.zip** first. This notebook uses PRISM 24Q2 and DepMap 26Q3 to produce data summaries, plots, and baseline results on the CPU."),
    ("code", BOOTSTRAP),
    ("markdown", "## Locate the DepMap 26Q3 inputs\n\nThe download command fetches the pinned PRISM files. If DepMap serves a browser verification page, use its [26Q3 download page](https://depmap.org/portal/download/all/?releasename=DepMap+Public+26Q3), place the five files in Drive or a Kaggle Dataset, set `OMICS_DIR`, and rerun these cells. See the project README for exact filenames."),
    ("code", CPU_CONFIG),
    ("code", 'run("download", *COMMON)'),
    ("code", 'run("prepare", *COMMON)'),
    ("code", 'run("eda", *COMMON)'),
    ("code", 'import pandas as pd\nfrom IPython.display import Image, display\ndisplay(pd.read_csv(OUT / "eda/cohort_summary.csv"))\ndisplay(Image(filename=str(OUT / "eda/response_distributions.png")))\nif (OUT / "eda/expression_pca.png").exists():\n    display(Image(filename=str(OUT / "eda/expression_pca.png")))'),
    ("markdown", "## Train the baselines\n\nThe quick run uses five grouped outer folds for all four drugs, two inner folds, three penalty settings, and three random draws. Set `QUICK_BASELINES = False` for the full tuning grid and ten draws. If this is a rerun in the same session, start here once the setup and data preparation cells have finished."),
    ("code", 'QUICK_BASELINES = True\nquick_args = ["--quick"] if QUICK_BASELINES else []\nrun("baseline", *COMMON, *BASELINE_ARGS, *quick_args)\nrun("report", *COMMON)\nrun("bundle", *COMMON)\ndisplay(pd.read_csv(OUT / "baseline/model_summary.csv").query("method == \'all_eligible\'"))'),
    ("markdown", "## Optional EGFR allele audit\n\nSet `RUN_EGFR_VARIANTS = True` if you have the variant-level CSV and want to inspect individual alleles. The exploratory analysis above already produces the EGFR hotspot summary."),
    ("code", 'RUN_EGFR_VARIANTS = False\nif RUN_EGFR_VARIANTS:\n    run("egfr-variants", *COMMON)'),
    ("markdown", "## Prepare independent CRISPR hits and the LLM handoff\n\nThese commands prepare two independent inputs. The LLM prompts use mechanism descriptions, gene annotations, and column names. The HCC827 published hits are used only for overlap analysis."),
    ("code", 'run("crispr", *COMMON)\nrun("report", *COMMON)\nrun("bundle", *COMMON)\nrun("prompts", *COMMON)'),
    ("code", CPU_BUNDLE),
]
GPU = [
    ("markdown", "# OncoSelect · Llama gene and measurement selection\n\nUse a CUDA GPU, internet access, the updated **oncoselect-cloud.zip**, and your existing **oncoselect-handoff.zip** from notebook 1. In Colab put the handoff under `/content` or mount Drive. In Kaggle attach both ZIPs as notebook inputs. Add an `HF_TOKEN` notebook secret from the Hugging Face account approved for [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)."),
    ("code", BOOTSTRAP),
    ("code", GPU_CONFIG),
    ("markdown", "## Generate five rankings per drug and input set\n\nThe first run downloads the checkpoint. Llama loads it in 4-bit NF4 and samples at temperature 0.2 using seeds 1–5. The default runs the two erlotinib input sets. Completed seeds are reused when the same model, prompts, and revision are present."),
    ("code", GPU_RUN),
    ("markdown", "## Evaluate the nominated pairs\n\nThis fits elastic net on the CPU using the same outer folds as the baseline notebook. Compare Llama with the random and statistical controls in `with_llm/`."),
    ("code", 'run("evaluate-llm", *COMMON, *DRUG_ARGS)\nrun("crispr", *COMMON)\nrun("report", *COMMON)\nrun("bundle", *COMMON)\nfrom IPython.display import Image, display\ndisplay(Image(filename=str(OUT / "with_llm/predictive_performance.png")))\nprint("Download:", str(OUT) + "-results.zip")'),
]


def write_notebook(filename, cells):
    records = []
    for number, (kind, source) in enumerate(cells, 1):
        item = {"cell_type": kind, "id": f"oncoselect-{number}", "metadata": {},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        records.append(item)
    notebook = {"cells": records, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks" / filename).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")


def main():
    write_notebook("01_interim_baselines.ipynb", CPU)
    write_notebook("02_llm_selection.ipynb", GPU)
    files = [ROOT / name for name in ["README.md", "requirements.txt", "requirements-llm.txt"]]
    for folder, pattern in [("oncoselect", "*.py"), ("config", "*.json")]:
        files.extend(sorted((ROOT / folder).glob(pattern)))
    files.extend(ROOT / "notebooks" / name for name in
                 ["01_interim_baselines.ipynb", "02_llm_selection.ipynb"])
    with ZipFile(ROOT / "oncoselect-cloud.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))


if __name__ == "__main__":
    main()
