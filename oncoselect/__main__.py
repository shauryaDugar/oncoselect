"""Commands used by the Colab and Kaggle notebooks."""

import argparse
import json
import os
import shutil
from pathlib import Path
from platform import python_version

from . import crispr, data, evaluate, final, llm, report, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["download", "prepare", "eda", "baseline", "prompts", "llm",
                                         "collect", "evaluate-llm", "crispr", "egfr-variants", "report", "bundle",
                                         "final-evaluate", "final-summary", "final-crispr"])
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("outputs/interim"))
    parser.add_argument("--config", type=Path, default=Path("config/interim.json"))
    parser.add_argument("--drugs", nargs="+")
    parser.add_argument("--quick", action="store_true", help="Use a smaller tuning grid for the baselines")
    parser.add_argument("--tested-genes", type=Path)
    parser.add_argument("--exclude-egfr-hotspot", action="store_true",
                        help="Refit the final erlotinib evaluation without hotspot-positive lines")
    parser.add_argument("--revision", default=llm.MODEL_REVISION, help="Hugging Face revision for Llama")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.quick:
        if args.step != "baseline":
            parser.error("--quick is only available for baseline")
        config.update(inner_folds=2, random_draws=3, alpha_fractions=[1.0, 0.2, 0.05], l1_ratios=[0.5])
    if args.drugs and set(args.drugs) - config["drugs"].keys():
        parser.error("Unknown --drugs value")
    if args.step == "final-evaluate" and (not args.drugs or len(args.drugs) != 1):
        parser.error("Use --drugs with one drug per final-evaluate run")
    if args.exclude_egfr_hotspot and (args.step != "final-evaluate" or args.drugs != ["erlotinib"]):
        parser.error("--exclude-egfr-hotspot requires final-evaluate --drugs erlotinib")
    args.out.mkdir(parents=True, exist_ok=True)
    llm_dir = args.out / "llm"
    if args.step == "download":
        sources.fetch(args.raw, list(data.MODES))
    elif args.step == "prepare":
        data.prepare(args.raw, args.data, config)
    elif args.step == "eda":
        report.eda(args.data, args.out / "eda")
    elif args.step == "egfr-variants":
        data.egfr_variants(sources.paths(args.raw, ["variants"])["variants"], args.data, args.out / "eda")
    elif args.step == "prompts":
        sources.fetch(args.raw, ["annotations"])
        annotations = sources.paths(args.raw, ["annotations"])["annotations"]
        llm.prompts(args.data, annotations, config, llm_dir)
        sources.manifest({"annotations": annotations}, llm_dir / "annotation_manifest.json")
    elif args.step == "llm":
        llm.generate(llm_dir, args.drugs, args.revision)
    elif args.step == "collect":
        llm.collect(llm_dir, args.drugs)
    elif args.step in ("baseline", "evaluate-llm", "final-evaluate"):
        import numpy
        import pandas
        import sklearn

        ranking = None
        llm_provenance = {}
        if args.step != "baseline":
            ranking = json.loads((llm_dir / "rankings.json").read_text())
            if not args.drugs:
                args.drugs = list(ranking)
            for drug in args.drugs:
                if drug not in ranking:
                    parser.error(f"No collected rankings for {drug}")
            audit = json.loads((llm_dir / "generation_audit.json").read_text())
            runs = [row for row in audit if row["drug"] in args.drugs]
            models = {row.get("model") for row in runs}
            revisions = {row["revision"] for row in runs}
            if models != {llm.MODEL} or len(revisions) != 1:
                parser.error("Generate rankings with the current Llama notebook before evaluation.")
            if args.step == "final-evaluate":
                expected = {(drug, arm, seed) for drug in args.drugs for arm in data.ARMS for seed in llm.SEEDS}
                records = {(row["drug"], row["arm"], row["seed"]) for row in runs if row["accepted"] > 0}
                if records != expected or len(runs) != len(expected) or set(ranking[args.drugs[0]]) != set(data.ARMS):
                    parser.error("Collect all ten valid Llama seed files for the requested drug.")
                if args.revision != llm.MODEL_REVISION and revisions != {args.revision}:
                    parser.error("The collected rankings do not match --revision.")
            llm_provenance = {"llm_model": llm.MODEL, "llm_revision": next(iter(revisions)),
                              "llm_quantization": llm.QUANTIZATION, "llm_temperature": llm.TEMPERATURE,
                              "llm_seeds": list(llm.SEEDS)}
        if json.loads((args.data / "preparation_config.json").read_text()) != config["drugs"]:
            parser.error("Drug configuration changed after preparation. Rerun prepare and EDA.")
        run = args.out / ("with_llm" if ranking is not None else "baseline")
        if args.step == "final-evaluate":
            config["final_analysis"] = True
            if args.exclude_egfr_hotspot:
                config["exclude_egfr_hotspot"] = True
                run = args.out / "egfr_refit" / "with_llm"
            else:
                run = args.out / "runs" / args.drugs[0] / "with_llm"
            (run / "run_settings.json").unlink(missing_ok=True)
        evaluate.evaluate(args.data, run, config, ranking, args.drugs)
        runtime = {"python": python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
                   "quick": args.quick,
                   "scikit_learn": sklearn.__version__, "drugs": args.drugs or list(config["drugs"]),
                   "config": config, **llm_provenance}
        (run / "run_settings.json").write_text(json.dumps(runtime, indent=2) + "\n")
    elif args.step == "final-summary":
        final.summarize(args.data, args.out, config, args.drugs or list(config["drugs"]))
    elif args.step in ("crispr", "final-crispr"):
        screen = args.out / "crispr"
        workbook = crispr.prepare_screen(args.raw, screen)
        sources.manifest({"published_hits_workbook": args.raw / sources.SOURCES["crispr"][0],
                          **({"tested_genes": args.tested_genes} if args.tested_genes else {})},
                         screen / "source_manifest.json")
        if args.step == "final-crispr":
            directory = args.out / "runs" / "erlotinib" / "with_llm"
            if not (directory / "run_settings.json").is_file():
                parser.error("Complete final-evaluate --drugs erlotinib first.")
            crispr.final_overlap(args.data, screen, directory, config, args.tested_genes)
        else:
            for run in ["baseline", "with_llm"]:
                features = args.out / run / "selected_features.csv"
                if features.exists():
                    crispr.overlap(args.data, screen, features, args.tested_genes,
                                   destination=screen / f"{run}_erlotinib_overlap.csv")
        print(workbook)
    elif args.step == "report":
        report.report(args.data, args.out)
    elif args.step == "bundle":
        archive = shutil.make_archive(str(args.out) + "-results", "zip", args.out)
        print(os.path.abspath(archive))


if __name__ == "__main__":
    main()
