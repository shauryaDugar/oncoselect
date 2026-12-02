# Four-drug evaluation

The outcome is viability log₂ fold change at 2.5 µM in the PRISM primary screen. Each drug uses five patient-grouped test folds. Its DNA and DNA + RNA results use the same held-out cell lines. The table gives pooled out-of-fold R². The statistical selector used the same drug-specific shortlist and number of measurements per type as Llama.

| Drug | Cell lines | DNA Llama | DNA statistical | DNA + RNA Llama | DNA + RNA statistical | DNA + RNA all eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Erlotinib | 487 | 0.085 | 0.064 | 0.120 | 0.136 | 0.177 |
| Disulfiram | 487 | 0.023 | 0.027 | 0.161 | 0.135 | 0.136 |
| Paclitaxel | 483 | 0.010 | −0.003 | −0.006 | 0.015 | −0.003 |
| Tepoxalin | 486 | −0.013 | −0.001 | −0.024 | 0.060 | 0.043 |

Every positive Llama–statistical R² difference has a paired 95% bootstrap interval that includes zero. For tepoxalin with RNA, Llama scored 0.084 R² lower than the statistical selector (95% interval for the difference −0.129 to −0.037). Adding Llama-selected measurements to a lineage-only predictor increased pooled R² for erlotinib and disulfiram in both input sets. Paired intervals and the lineage-plus-statistical comparison are in the evaluation tables.

## Erlotinib checks

- **EGFR hotspot.** The main cohort contains eight hotspot-positive lines. The saved sensitivity check compares the full cohort, scoring only the hotspot-zero lines, and refitting on the 479 hotspot-zero lines.
- **PIK3CB selection.** Llama selected PIK3CB in all five folds for both input sets. The statistical selector using the same shortlist selected it in four DNA folds and three DNA + RNA folds. When 5,000 matched random gene rankings were each reused across folds, PIK3CB appeared in every fold in 16.5% of DNA rankings and 8.0% of DNA + RNA rankings.
- **PIK3CB ablation.** Removing all PIK3CB measurements changed Llama R² from 0.085 to 0.081 for DNA and from 0.120 to 0.119 for DNA + RNA. The paired intervals include zero in both cases.
- **Perturbation evidence.** PIK3CB was Llama’s only match in the original HCC827 screen at the broader cutoff. At the stricter cutoff, Llama had zero matches and the statistical selector matched to the same gene count and measurement mix had median overlaps of two for DNA and one for DNA + RNA. The available HCC827 tables list selected hits. The complete list of tested genes has yet to be verified, so these comparisons describe overlap. [Zeng et al., HCC827 screen](https://doi.org/10.7554/eLife.50223)
- **Second screen.** Llama and the statistical panels had zero overlaps with the 81 high-confidence genes in an independent NCI-H820 screen. [Lee et al., Supplementary Tables 3 and 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC7858278/)

## Files

| Path | Contents |
| --- | --- |
| [evaluation/model_summary.csv](evaluation/model_summary.csv) | Pooled and fold-level summaries, feature counts, and fit diagnostics |
| [evaluation/paired_comparisons.csv](evaluation/paired_comparisons.csv) | Paired changes in held-out error and R² with patient-group bootstrap intervals |
| [evaluation/lineage_comparison.csv](evaluation/lineage_comparison.csv) | Improvement over lineage alone for Llama and statistical selectors |
| [evaluation/predictions.csv.gz](evaluation/predictions.csv.gz) | Held-out predictions and observed PRISM viability keyed by public ACH cell-line identifiers |
| [evaluation/selected_features.csv](evaluation/selected_features.csv) | Selected gene measurements and fitted coefficients. For the all-eligible model, only nonzero coefficients are retained. |
| [evaluation/fold_metrics.csv](evaluation/fold_metrics.csv) and [evaluation/run_settings.json](evaluation/run_settings.json) | Training settings, regularization choices per fold, model revision, and runtime versions |
| [evaluation/llm_random_comparison.csv](evaluation/llm_random_comparison.csv) | Predictive R² compared with the matched random panels |
| [evaluation/egfr_robustness.csv](evaluation/egfr_robustness.csv) and [egfr_refit/](egfr_refit/) | EGFR sensitivity results and saved refit outputs |
| [llm/](llm/) | Prompts, 40 generated responses, parser audit, and aggregated rankings |
| [crispr/](crispr/) and [erlotinib_audit/](erlotinib_audit/) | Published screen overlaps, random calibration, and PIK3CB selection and ablation checks |

The prediction exports omit the copied lineage column. The lineage models and their comparison tables are present in the evaluation. The saved model records contain settings and available fitted coefficients. Refit models with the pipeline if you need executable estimators.

## Reproduce the erlotinib checks

From the repository root, install `requirements.txt` and use the prepared input directory or the notebook handoff ZIP as the second argument. To exactly reproduce the nested splits in the ablation, use scikit-learn 1.6.1 as recorded in the run settings.

```bash
python -m scripts.audit_erlotinib_selection results/final data/processed --lee-workbook MOL2-15-487-s002.xlsx
python -m scripts.ablate_pik3cb results/final data/processed
```

Both commands write to `outputs/erlotinib_audit/` by default. Download [the Lee et al. supplementary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC7858278.1/MOL2-15-487-s002.xlsx) to reproduce the NCI-H820 comparison. Its SHA-256 is `47139f61f65864a478c1c667e3a7882d7064ec01d037e573400147c0867b3b70`.

For a full CPU refit, copy `results/final/llm/` to `outputs/final/llm/`, then run `python -m oncoselect final-evaluate --out outputs/final --drugs erlotinib` once per drug with the prepared inputs. Use `final-summary` and `final-crispr` with the same output directory to regenerate the combined evaluation and CRISPR tables.

## Data and model sources

- Viability and compound metadata come from the Broad Institute’s PRISM Repurposing Public 24Q2 release. [Dataset and CC BY 4.0 license](https://figshare.com/articles/dataset/Repurposing_Public_24Q2/25917643)
- Cell-line molecular measurements and metadata come from DepMap Public 26Q3, The Cancer Dependency Map Project at Broad Institute. This repository includes results for nonprofit research. The source manifest records the original filenames and checksums. [DepMap release](https://depmap.org/portal/download/all/?releasename=DepMap+Public+26Q3) · [Data terms](https://depmap.org/portal/terms/)
- Rankings were generated with Meta Llama 3.1 8B Instruct at revision `0e9e39f249a16976918f6564b8830bc894c89659`. [Model card and license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
