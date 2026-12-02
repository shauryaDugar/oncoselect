# OncoSelect

OncoSelect compares LLM-guided, statistical, and random selection of gene measurements for predicting drug response in cancer cell lines. It uses viability log₂ fold change from PRISM Repurposing Public 24Q2, molecular profiles from DepMap Public 26Q3, and elastic-net regression.

## Saved evaluation

The [four-drug evaluation](results/final/README.md) includes out-of-fold predictions, model and feature summaries, fitted feature coefficients, Llama rankings and generation records, and the erlotinib CRISPR and sensitivity analyses. The saved rankings can be reused without running Llama again.

## Run the full evaluation

Generate the source bundle and notebooks with `python3 scripts/build_final_bundle.py`. The command packages files locally.

1. Put `oncoselect-final-cloud.zip`, `oncoselect-handoff.zip`, and the saved erlotinib results archive `interim-results (1).zip` in the Colab Drive folder `oncoselect-final`, or attach them as private inputs on Kaggle. The handoff carries the prepared matrices and frozen prompts. The results archive supplies the ten saved erlotinib answers.
2. Open [notebook 03](notebooks/03_final_predictive_analysis.ipynb) on a CPU runtime and run numbered sections 1–3. This produces an erlotinib checkpoint and `oncoselect-erlotinib-review.zip` with predictive scores, the lineage comparison, and CRISPR overlap by hit direction and threshold. Leave `TESTED_GENES` empty for overlap only, or use a verified complete tested-gene CSV with a `gene` column.
3. Open [notebook 04](notebooks/04_final_llama_rankings.ipynb) on a GPU runtime with the `HF_TOKEN` secret. It uses the recorded Llama revision and reuses matching seed files. Move `oncoselect-final-rankings.zip` into the input folder for notebook 03. Colab does this automatically when both notebooks use the same Drive folder.
4. Resume notebook 03 and run section 4 to complete the four-drug comparison. Completed drug fits are saved in separate checkpoint ZIPs. In section 5, refit erlotinib after excluding positive EGFR hotspot calls and optionally provide the DepMap variant CSV for an allele-level table. Download `oncoselect-final-evaluation.zip` after section 5.

The full evaluation logs input measurement counts and out-of-fold predictions. Its score table and separate lineage comparison use the same held-out lines for competing methods. The intervals in `paired_comparisons.csv` resample patient groups with the predictions held fixed. They describe uncertainty on the evaluated cohort. The two lineage models learn from within-lineage differences in both response and selected measurements, using averages computed on the training subset. A previously unseen lineage uses the overall training average as its starting prediction.

## Run in Colab or Kaggle

1. Generate the code bundle with `python3 scripts/build_cloud_bundle.py`. Upload [`notebooks/01_interim_baselines.ipynb`](notebooks/01_interim_baselines.ipynb) to Colab or import it into a Kaggle notebook. Use a CPU runtime with internet access. In Colab, upload the generated `oncoselect-cloud.zip` when the setup cell asks for it. On Kaggle, attach it as a Dataset file.
2. The notebook downloads the two pinned PRISM files. If DepMap asks for browser verification, get the five CSVs from the [DepMap Public 26Q3 download page](https://depmap.org/portal/download/all/?releasename=DepMap+Public+26Q3). Put them in one Drive folder or Kaggle Dataset and set `OMICS_DIR` in the notebook. In Colab, mount Drive using `from google.colab import drive; drive.mount("/content/drive")` in a separate cell.
3. Run the CPU notebook through the baseline results cell. The default quick run keeps five outer folds and all four drugs, with a smaller tuning grid and three random draws. Set `QUICK_BASELINES = False` for the full tuning grid and ten draws. The main download is `outputs/interim-results.zip` inside the extracted project. For the GPU step, also finish the prompt and handoff cells to create `oncoselect-handoff.zip` at the cloud workspace root. The notebook prints both paths.
4. Open [`notebooks/02_llm_selection.ipynb`](notebooks/02_llm_selection.ipynb) with a CUDA GPU and internet access. Use the code bundle and the handoff from notebook 1. Place the handoff at `/content/oncoselect-handoff.zip` or set `HANDOFF` to its Drive path in Colab. On Kaggle the notebook discovers attached ZIPs. Add an `HF_TOKEN` notebook secret from the Hugging Face account approved for [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). The notebook runs erlotinib first with five seeds per input set. Set `DRUGS = []` to run all four drugs. Download the refreshed results archive afterward.

For Colab, use the file pane to upload large files or mount Drive. Kaggle's internet setting is needed for dependency and model downloads. Keep the result ZIP and handoff outside ephemeral session storage if you plan to resume later. A GPU is only used for Llama inference. Elastic net uses the cloud CPU in either notebook.

Download, preparation, and exploratory analysis run in separate cells and print elapsed time. Once preparation finishes, rerun the analysis or training cells directly in the same session. The separate variant-level EGFR audit is optional and off by default. The main analysis still produces the EGFR hotspot summary.

| DepMap 26Q3 file | Purpose |
| --- | --- |
| `Model.csv` | ACH model IDs, lineage, and patient grouping when available |
| `OmicsSomaticMutationsMatrixHotspot.csv` | Hotspot mutation summary |
| `OmicsSomaticMutationsMatrixDamaging.csv` | Damaging mutation summary |
| `OmicsCNGeneWGS.csv` | Relative gene copy number. The loader also recognizes `OmicsCNGene.csv` if supplied from the intended release. |
| `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` | Baseline RNA expression, log₂(TPM + 1) |
| `OmicsSomaticMutations.csv` (optional) | Model-level variant annotations for the EGFR allele audit |

Use the same release for all DepMap inputs and keep the downloaded filenames. CSVs compressed with gzip also work. The pipeline filters to the default profile per ACH model when a default flag is supplied and stops if multiple profiles still match. The source manifest records filenames and SHA-256 checksums.

## What to open after the run

| Output | Contents |
| --- | --- |
| `analysis_summary.md` | Cohort counts, run settings, and evaluation tables |
| `eda/` | Response, feature distribution, and missingness plots, expression PCA by lineage, and erlotinib response by EGFR hotspot summary |
| `baseline/`, `with_llm/` | Out-of-fold predictions, fold metrics, model and feature counts, random-set calibration, expression deltas, and selection stability |
| `llm/` | Frozen prompts, raw responses and revisions, parser audit, ranked pairs, votes, and rationales |
| `crispr/` | HCC827 published sensitizing and resistance hits, with fold-level overlap after evaluation |
| `treatments.csv`, `source_manifest.json` | Exact PRISM compounds, screen, dose, and input provenance |

The code can also be run directly in a cloud terminal using `python -m oncoselect --help`.

To add a tested-gene background once you have it, pass `--tested-genes path/to/hcc827_tested.csv` to the `crispr` command. The file needs a `gene` column and should represent the actual erlotinib-versus-DMSO screen. The published hit workbook supports overlap now. It cannot supply the denominator for enrichment.
