"""Build the two cloud notebooks and the source-only archive for the final evaluation."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from build_cloud_bundle import ROOT, write_notebook


SETUP = '''from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

KAGGLE = Path("/kaggle/working").is_dir()
COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
WORK = Path("/kaggle/working" if KAGGLE else "/content" if COLAB else ".").resolve()
ROOT = WORK / "oncoselect-final"
if COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

# Change this if your files are in a different Drive folder or Kaggle Dataset.
INPUT_DIR = Path("/content/drive/MyDrive/oncoselect-final" if COLAB else "/kaggle/input" if KAGGLE else WORK)
if not INPUT_DIR.is_dir():
    raise FileNotFoundError(f"Put the input files in {INPUT_DIR}, or change INPUT_DIR.")
SAVE_DIR = INPUT_DIR if COLAB else WORK
DRUGS = ["erlotinib", "disulfiram", "paclitaxel", "tepoxalin"]
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
DATA, RAW, OUT = ROOT / "data/processed", ROOT / "data/raw", ROOT / "outputs/final"


def find_input(name, anchor=None):
    for base in (SAVE_DIR, INPUT_DIR):
        direct = base / name
        if direct.is_file():
            return direct
    matches = sorted(path for path in INPUT_DIR.rglob(name) if not path.is_relative_to(ROOT))
    if not matches and anchor:
        anchor = Path(anchor)
        matches = sorted({path.parents[len(anchor.parts) - 1] for path in INPUT_DIR.rglob(anchor.as_posix())
                          if not path.is_relative_to(ROOT)})
    if len(matches) > 1:
        raise ValueError(f"Multiple copies of {name}. Set INPUT_DIR to the folder with the intended copy.")
    return next(iter(matches), None)


def import_input(name, dest, prefixes=(), anchor=None, required=True):
    source = find_input(name, anchor)
    if source is None:
        if required:
            raise FileNotFoundError(f"Could not find {name} under {INPUT_DIR}")
        return False
    dest.mkdir(parents=True, exist_ok=True)
    if source.is_dir():  # Kaggle may expand an attached ZIP.
        for prefix in prefixes:
            item = source / prefix
            target = dest / prefix
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            elif item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
        return True
    try:
        with ZipFile(BytesIO(source.read_bytes())) as archive:
            for item in archive.infolist():
                if prefixes and not any(item.filename.startswith(p) for p in prefixes):
                    continue
                if not (dest / item.filename).resolve().is_relative_to(dest.resolve()):
                    raise ValueError(f"Unexpected path in {source.name}: {item.filename}")
                if item.header_offset < 0:
                    raise BadZipFile("The ZIP is incomplete")
                archive.extract(item, dest)
    except (BadZipFile, OSError) as exc:
        raise ValueError(f"Could not read {source.name}. Use a complete copy from Drive or Kaggle.") from exc
    return True


import_input("oncoselect-final-cloud.zip", ROOT,
             ("oncoselect/", "config/", "requirements.txt", "requirements-llm.txt"),
             anchor="oncoselect/final.py")
import_input("oncoselect-handoff.zip", ROOT,
             ("data/processed/", "data/raw/elife-50223-supp1-v2.xlsx", "outputs/interim/llm/prompts.json"),
             anchor="data/processed/preparation_config.json")
prompt = ROOT / "outputs/interim/llm/prompts.json"
if not (DATA / "preparation_config.json").is_file() or not prompt.is_file():
    raise FileNotFoundError("The handoff must contain the prepared matrices and frozen prompts.")
RAW.mkdir(parents=True, exist_ok=True)
(OUT / "llm").mkdir(parents=True, exist_ok=True)
shutil.copy2(prompt, OUT / "llm/prompts.json")

# The saved erlotinib generations let the first evaluation run on CPU.
if not (OUT / "llm/raw").is_symlink():
    import_input("interim-results (1).zip", OUT, ("llm/raw/erlotinib/",),
                 anchor="llm/generation_audit.json", required=False)
os.chdir(ROOT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
COMMON = ["--data", DATA, "--raw", RAW, "--out", OUT, "--revision", REVISION]


def run(step, *args):
    subprocess.run([sys.executable, "-u", "-m", "oncoselect", step, *map(str, (*COMMON, *args))], check=True)


def checkpoint(name, *paths):
    local = WORK / name
    temporary = local.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for path in paths:
            for member in ([path] if path.is_file() else sorted(path.rglob("*"))):
                if member.is_file():
                    archive.write(member, member.relative_to(OUT))
    temporary.replace(local)
    if SAVE_DIR != WORK:
        target = SAVE_DIR / name
        copied = target.with_suffix(".tmp")
        shutil.copy2(local, copied)
        copied.replace(target)
    print(f"Saved {SAVE_DIR / name}")
    return local


print("Ready:", ROOT)
'''


CPU = [
    ("markdown", """# 03 · Final predictive analysis (CPU)

Use an internet-enabled CPU runtime. In Colab, put `oncoselect-final-cloud.zip`, `oncoselect-handoff.zip`, and `interim-results (1).zip` in the Drive folder `oncoselect-final`. In Kaggle, attach them as a private input dataset. The three files provide the new code, prepared data, and the previously generated erlotinib answers.

Start with cells 1–3. Notebook 04 supplies the rankings for the other drugs."""),
    ("markdown", "## 1. Restore the package, data, and saved erlotinib answers"),
    ("code", SETUP),
    ("markdown", "## 2. Run the erlotinib comparison"),
    ("code", '''import pandas as pd
from IPython.display import display

def evaluate_drug(drug):
    name = f"oncoselect-{drug}-checkpoint.zip"
    run_dir = OUT / "runs" / drug
    if not (run_dir / "with_llm/run_settings.json").is_file():
        import_input(name, OUT, (f"runs/{drug}/",),
                     anchor=f"runs/{drug}/with_llm/run_settings.json", required=False)
    if (run_dir / "with_llm/run_settings.json").is_file():
        print(f"Using completed {drug} run. Remove its checkpoint and run directory to refit.")
        return
    if not (OUT / "llm/raw" / drug).is_dir():
        raise FileNotFoundError(f"No saved {drug} answers. Attach the results or rankings ZIP before this step.")
    run("collect", "--drugs", drug)
    run("final-evaluate", "--drugs", drug)
    checkpoint(name, run_dir)

evaluate_drug("erlotinib")
run("final-summary", "--drugs", "erlotinib")
display(pd.read_csv(OUT / "evaluation/model_summary.csv").loc[
    lambda rows: ~rows["method"].str.startswith("random_"),
    ["arm", "method", "oof_r2", "oof_rmse", "median_input_features", "median_nonzero_coefficients"],
])
'''),
    ("markdown", """## 3. Compare the erlotinib panels with the published CRISPR hits

Leave `TESTED_GENES` empty to report overlap with the published hit lists. Set it to a CSV with a `gene` column only if it is the verified complete list of genes tested in the HCC827 screen."""),
    ("code", '''TESTED_GENES = None
tested = ["--tested-genes", TESTED_GENES] if TESTED_GENES else []
run("final-crispr", *tested)
display(pd.read_csv(OUT / "crispr/erlotinib_overlap_summary.csv").query("method == 'llm_pairs'"))
checkpoint("oncoselect-erlotinib-review.zip", OUT / "evaluation", OUT / "crispr",
           OUT / "llm/generation_audit.json")
'''),
    ("markdown", "## 4. Import the rankings from notebook 04 and finish the other drugs"),
    ("code", '''import_input("oncoselect-final-rankings.zip", OUT, ("llm/raw/",),
             anchor="llm/final_rankings_manifest.json")
for drug in DRUGS:
    evaluate_drug(drug)
run("collect", "--drugs", *DRUGS)
run("final-summary")
run("final-crispr", *tested)
checkpoint("oncoselect-final-evaluation.zip", OUT / "evaluation", OUT / "crispr",
           OUT / "llm", OUT / "egfr_refit", OUT / "eda")
'''),
    ("markdown", """## 5. Erlotinib hotspot robustness

Refit the main erlotinib models with hotspot-positive lines removed from training and scoring. To also export individual EGFR changes, set `VARIANT_CSV` to the DepMap Public 26Q3 `OmicsSomaticMutations.csv` or `.csv.gz`."""),
    ("code", '''VARIANT_CSV = None
if VARIANT_CSV:
    variant_path = Path(VARIANT_CSV).resolve()
    if not variant_path.is_file():
        raise FileNotFoundError(variant_path)
    if variant_path.name not in {"OmicsSomaticMutations.csv", "OmicsSomaticMutations.csv.gz"}:
        raise ValueError("Use the 26Q3 OmicsSomaticMutations.csv or OmicsSomaticMutations.csv.gz file.")
    link = RAW / variant_path.name
    if not link.exists():
        link.symlink_to(variant_path)
    run("egfr-variants")
run("collect", "--drugs", *DRUGS)
run("final-evaluate", "--drugs", "erlotinib", "--exclude-egfr-hotspot")
run("final-summary")
checkpoint("oncoselect-final-evaluation.zip", OUT / "evaluation", OUT / "crispr",
           OUT / "llm", OUT / "egfr_refit", OUT / "eda")
'''),
]


GPU = [
    ("markdown", """# 04 · Complete the Llama rankings (GPU)

Use an internet-enabled GPU runtime and add the approved Hugging Face token as a notebook secret named `HF_TOKEN`. Use the same three inputs and folder as notebook 03. Download or copy the resulting `oncoselect-final-rankings.zip` into the input folder for notebook 03. In Colab it is saved there automatically."""),
    ("markdown", "## 1. Restore the package and frozen prompts"),
    ("code", SETUP),
    ("markdown", "## 2. Generate missing answers and save the validated rankings"),
    ("code", '''import getpass
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime and rerun the setup cell.")
if "HF_TOKEN" not in os.environ:
    if COLAB:
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    elif KAGGLE:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face token: ")

# Keep completed seed files on Drive so a disconnect does not restart generation.
if COLAB:
    raw_answers = OUT / "llm/raw"
    saved_answers = SAVE_DIR / "llama-seed-cache"
    saved_answers.mkdir(exist_ok=True)
    if not raw_answers.is_symlink():
        if raw_answers.is_dir():
            shutil.copytree(raw_answers, saved_answers, dirs_exist_ok=True)
            shutil.rmtree(raw_answers)
        raw_answers.symlink_to(saved_answers, target_is_directory=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-llm.txt"], check=True)
run("llm", "--drugs", *DRUGS)
audit = json.loads((OUT / "llm/generation_audit.json").read_text())
assert len(audit) == 40 and {row["revision"] for row in audit} == {REVISION}
manifest = OUT / "llm/final_rankings_manifest.json"
manifest.write_text(json.dumps({"drugs": DRUGS, "revision": REVISION, "records": len(audit)}, indent=2))
checkpoint("oncoselect-final-rankings.zip", OUT / "llm/raw", OUT / "llm/prompts.json",
           OUT / "llm/rankings.json", OUT / "llm/generation_audit.json", manifest)
'''),
]


def main():
    notebooks = {"03_final_predictive_analysis.ipynb": CPU, "04_final_llama_rankings.ipynb": GPU}
    for name, cells in notebooks.items():
        write_notebook(name, cells)
    files = [ROOT / name for name in ["README.md", "requirements.txt", "requirements-llm.txt"]]
    files.extend(sorted((ROOT / "oncoselect").glob("*.py")))
    files.extend(sorted((ROOT / "config").glob("*.json")))
    files.extend(ROOT / "notebooks" / name for name in notebooks)
    with ZipFile(ROOT / "oncoselect-final-cloud.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))


if __name__ == "__main__":
    main()
