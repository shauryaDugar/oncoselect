"""Freeze and rank LLM nominations from mechanism and annotation text only."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ARMS, OMICS

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REVISION = "main"
SEEDS = range(1, 6)
TEMPERATURE = 0.2
QUANTIZATION = "NF4"
SYSTEM = "You prioritize measurements for a cell-line pharmacogenomics experiment. Follow the JSON schema exactly."


def prompts(data: Path, annotations: Path, config: dict, out: Path) -> None:
    table = pd.read_csv(annotations, sep="\t", usecols=["Symbol", "description", "type_of_gene"], dtype=str)
    table = table.drop_duplicates("Symbol").set_index("Symbol")
    availability = {}
    for modality in OMICS:
        with np.load(data / f"{modality}.npz", allow_pickle=False) as block:
            availability[modality] = set(block["genes"].tolist())
    prompts = {}
    for drug, spec in config["drugs"].items():
        prompts[drug] = {}
        for arm, modalities in ARMS.items():
            candidates = {}
            lines = []
            for gene in sorted(set(spec["genes"].split())):
                available = [mod for mod in modalities if gene in availability[mod]]
                if not available:
                    continue
                candidates[gene] = available
                annotation = "Description unavailable"
                if gene in table.index:
                    row = table.loc[gene]
                    annotation = f"{row['description']} ({row['type_of_gene']})"
                lines.append(f"{gene} | {annotation} | {', '.join(available)}")
            if not candidates:
                raise ValueError(f"No annotated candidates have available features for {drug}/{arm}")
            body = (
                f"Drug: {drug}. Assay: baseline profiles predict cell-line viability after drug treatment.\n"
                f"Mechanism: {spec['mechanism']}\n"
                "Measurement labels: hotspot = recurrent hotspot mutation summary; damaging = damaging mutation "
                "summary; copy_number = relative gene copy number; expression = baseline RNA abundance.\n"
                "Rank up to 40 distinct gene-measurement pairs from the catalogue below. Aim for 40 when "
                "plausible so later training-fold filters can remove unavailable signals. You may rank multiple "
                "measurements per gene when justified. Give a short mechanism-based rationale for each. "
                "Use only exact gene and measurement names listed together below. Do not cite published PRISM "
                "response analyses or drug-treated perturbation screens. Return only a JSON array in "
                "descending order, using objects with keys gene, measurement, reason.\n\n"
                + "\n".join(lines)
            )
            prompts[drug][arm] = {"messages": [{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": body}], "allowed": candidates}
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")


def parse(text: str, allowed: dict) -> tuple[list[dict], list[dict]]:
    # Accept chat wrappers and retain complete objects if generation was truncated.
    decoder = json.JSONDecoder()
    try:
        start = text.index("[")
        rows = decoder.raw_decode(text[start:])[0]
    except (ValueError, json.JSONDecodeError):
        rows = []
        for i, char in enumerate(text):
            if char == "{":
                try:
                    rows.append(decoder.raw_decode(text[i:])[0])
                except json.JSONDecodeError:
                    continue
    valid, rejected, seen = [], [], set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            rejected.append({"value": row, "error": "expected object"})
            continue
        gene = str(row.get("gene", "")).upper().strip()
        mod = str(row.get("measurement", "")).lower().strip()
        reason = row.get("reason")
        if mod not in allowed.get(gene, []) or (gene, mod) in seen or not isinstance(reason, str) or not reason.strip():
            rejected.append({"value": row, "error": "invalid or duplicate pair, or missing rationale"})
            continue
        valid.append({"gene": gene, "measurement": mod, "reason": reason.strip()})
        seen.add((gene, mod))
    return valid, rejected


def aggregate(runs: list[list[dict]]) -> list[dict]:
    counts = Counter()
    ranks, reasons = defaultdict(list), defaultdict(list)
    for run in runs:
        for rank, row in enumerate(run, 1):
            key = (row["gene"], row["measurement"])
            counts[key] += 1
            ranks[key].append(rank)
            reasons[key].append(row["reason"])
    order = sorted(counts, key=lambda key: (-counts[key], np.mean(ranks[key]), key))
    return [{"gene": g, "measurement": mod, "votes": counts[(g, mod)], "mean_rank": float(np.mean(ranks[(g, mod)])),
             "reasons": list(dict.fromkeys(reasons[(g, mod)]))} for g, mod in order]


def generate(out: Path, only=None, revision=MODEL_REVISION) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU runtime for this notebook")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Add HF_TOKEN as a notebook secret from the Hugging Face account approved for Llama")
    prompt_book = json.loads((out / "prompts.json").read_text())
    print(f"Loading {MODEL} at revision {revision} (4-bit {QUANTIZATION})…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, token=token, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, token=token, revision=revision, device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_compute_dtype=torch.float16)
    ).eval()
    commit = model.config._commit_hash or revision
    for drug in only or prompt_book:
        for arm, prompt in prompt_book[drug].items():
            work = out / "raw" / drug / arm
            work.mkdir(parents=True, exist_ok=True)
            messages = prompt["messages"]
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                     return_tensors="pt", return_dict=True).to(model.device)
            for seed in SEEDS:
                path = work / f"seed_{seed}.json"
                identity = {"model": MODEL, "revision": commit, "prompt_sha256": digest, "seed": seed,
                            "temperature": TEMPERATURE, "quantization": QUANTIZATION}
                if path.exists():
                    cached = json.loads(path.read_text())
                    if all(cached.get(k) == v for k, v in identity.items()) and parse(cached["text"], prompt["allowed"])[0]:
                        continue
                print(f"{MODEL} / {drug} / {arm} / seed {seed}", flush=True)
                set_seed(seed)
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=3600, do_sample=True, top_p=1.0,
                                            temperature=TEMPERATURE, pad_token_id=tokenizer.eos_token_id)
                text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps({**identity, "text": text}, indent=2) + "\n")
                temporary.replace(path)
    collect(out, only)


def collect(out: Path, only=None) -> None:
    prompt_book = json.loads((out / "prompts.json").read_text())
    rankings, audit = {}, []
    for drug in only or prompt_book:
        rankings[drug] = {}
        for arm, prompt in prompt_book[drug].items():
            runs = []
            digest = hashlib.sha256(json.dumps(prompt["messages"], sort_keys=True).encode()).hexdigest()
            revisions = set()
            for seed in SEEDS:
                path = out / "raw" / drug / arm / f"seed_{seed}.json"
                row = json.loads(path.read_text())
                expected = {"prompt_sha256": digest, "seed": seed, "model": MODEL,
                            "temperature": TEMPERATURE, "quantization": QUANTIZATION}
                if any(row.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Metadata mismatch in {path}")
                valid, rejected = parse(row["text"], prompt["allowed"])
                if not valid:
                    raise ValueError(f"No valid LLM output in {path}. Inspect the raw response and rerun generation.")
                revisions.add(row["revision"])
                runs.append(valid)
                audit.append({"drug": drug, "arm": arm, "seed": seed, "accepted": len(valid),
                              "rejected": rejected, "model": row["model"], "revision": row["revision"],
                              "temperature": row["temperature"], "quantization": row["quantization"]})
            if len(revisions) != 1:
                raise ValueError(f"Mixed model revisions for {drug}/{arm}")
            rankings[drug][arm] = aggregate(runs)
    (out / "rankings.json").write_text(json.dumps(rankings, indent=2) + "\n")
    (out / "generation_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
