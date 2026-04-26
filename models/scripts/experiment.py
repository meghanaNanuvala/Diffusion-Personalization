#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Update a global experiments registry CSV from run_meta.json (training)
or eval_meta.json (evaluation).

LoRA-aligned registry columns:
stage,run_id,rank,timestamp,method,base_model,dataset_name,subject,
model_output_dir,max_train_steps,learning_rate,train_batch_size,
gradient_accumulation_steps,resolution,precision,caption_column,
checkpointing_steps,gpu,cuda_version,torch_version,hostname,
eval_out_dir,eval_prompt_file,eval_ref_dir,eval_steps,eval_guidance,
eval_seeds,eval_precision,eval_height,eval_width,eval_dino_model,
n_images,latency_ms_mean,vram_mb_mean,clip_t_mean,clip_i_mean,
dino_i_mean,finished_at,note

Usage (TRAIN):
  python experiment.py \
    --registry_csv /path/to/record.csv \
    --stage train \
    --run_meta /path/to/run_meta.json \
    --note "LoRA naruto sd15, steps=15k, rank=4"

Usage (EVAL):
  python experiment.py \
    --registry_csv /path/to/record.csv \
    --stage eval \
    --eval_meta /path/to/eval_meta.json \
    --note "eval: 30 steps, g=7.5"
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List


def safeget(d: Dict[str, Any], path: str, default=None):
    cur = d
    for p in path.split("."):
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


def ensure_parent(path: str):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)


def clean_value(v: Any) -> str:
    """Convert None / NaN to empty string, otherwise stringify."""
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    s = str(v).strip()
    if s.lower() == "nan":
        return ""
    return s


def canon_seeds(seeds: Any) -> str:
    if isinstance(seeds, (list, tuple)):
        return "-".join(str(int(x)) for x in seeds)
    s = str(seeds).strip()
    if not s:
        return ""
    parts = [p for p in s.replace(",", " ").split() if p]
    return "-".join(parts)


def load_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []

    with open(path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    cleaned = []
    for r in rows:
        rr = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
        if not any(rr.values()):
            continue
        if rr.get("stage", "").lower() == "stage":
            continue
        cleaned.append(rr)
    return cleaned


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]):
    ensure_parent(path)

    seen = set()
    dedup = []
    for r in rows:
        key = (r.get("stage", ""), r.get("run_id", ""), r.get("timestamp", ""))
        if key in seen:
            for i in range(len(dedup) - 1, -1, -1):
                old_key = (
                    dedup[i].get("stage", ""),
                    dedup[i].get("run_id", ""),
                    dedup[i].get("timestamp", ""),
                )
                if old_key == key:
                    dedup.pop(i)
                    break
        seen.add(key)
        dedup.append(r)

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in dedup:
            w.writerow({k: clean_value(r.get(k, "")) for k in fieldnames})


def upsert(rows: List[Dict[str, str]], new_row: Dict[str, Any], key_fields: List[str]) -> List[Dict[str, str]]:
    key = tuple(clean_value(new_row.get(k, "")) for k in key_fields)
    out = []
    replaced = False

    for r in rows:
        k = tuple(clean_value(r.get(kf, "")) for kf in key_fields)
        if k == key:
            merged = {**r}
            for kk, vv in new_row.items():
                merged[kk] = clean_value(vv)
            out.append(merged)
            replaced = True
        else:
            out.append(r)

    if not replaced:
        out.append({kk: clean_value(vv) for kk, vv in new_row.items()})

    return out


def build_train_row(meta: Dict[str, Any], note: str) -> Dict[str, Any]:
    hp = meta.get("hyperparameters", {}) or {}
    hw = meta.get("hardware", {}) or {}

    return {
        "stage": "train",
        "run_id": safeget(meta, "run_id", ""),
        "rank": hp.get("rank", ""),
        "timestamp": safeget(meta, "timestamp", ""),
        "method": safeget(meta, "method", ""),
        "base_model": safeget(meta, "base_model", ""),
        "dataset_name": safeget(meta, "dataset_name", ""),
        "subject": safeget(meta, "subject", ""),
        "model_output_dir": safeget(meta, "paths.output_dir", ""),
        "max_train_steps": hp.get("max_train_steps", ""),
        "learning_rate": hp.get("learning_rate", ""),
        "train_batch_size": hp.get("train_batch_size", ""),
        "gradient_accumulation_steps": hp.get("gradient_accumulation_steps", ""),
        "resolution": hp.get("resolution", ""),
        "precision": hp.get("precision", ""),
        "caption_column": hp.get("caption_column", ""),
        "checkpointing_steps": hp.get("checkpointing_steps", ""),
        "gpu": hw.get("gpu", ""),
        "cuda_version": hw.get("cuda_version", ""),
        "torch_version": hw.get("torch_version", ""),
        "hostname": hw.get("hostname", ""),
        "eval_out_dir": "",
        "eval_prompt_file": "",
        "eval_ref_dir": "",
        "eval_steps": "",
        "eval_guidance": "",
        "eval_seeds": "",
        "eval_precision": "",
        "eval_height": "",
        "eval_width": "",
        "eval_dino_model": "",
        "n_images": "",
        "latency_ms_mean": "",
        "vram_mb_mean": "",
        "clip_t_mean": "",
        "clip_i_mean": "",
        "dino_i_mean": "",
        "finished_at": safeget(meta, "finished_at", ""),
        "note": note or "",
    }


def build_eval_row(meta: Dict[str, Any], note: str) -> Dict[str, Any]:
    cfg = meta.get("config", {}) or {}
    summ = meta.get("summary", {}) or {}

    return {
        "stage": "eval",
        "run_id": safeget(meta, "run_id", ""),
        "rank": "",
        "timestamp": safeget(meta, "timestamp", ""),
        "method": safeget(meta, "method", ""),
        "base_model": "",
        "dataset_name": "",
        "subject": "",
        "model_output_dir": safeget(meta, "paths.model_dir", ""),
        "max_train_steps": "",
        "learning_rate": "",
        "train_batch_size": "",
        "gradient_accumulation_steps": "",
        "resolution": "",
        "precision": "",
        "caption_column": "",
        "checkpointing_steps": "",
        "gpu": "",
        "cuda_version": "",
        "torch_version": "",
        "hostname": "",
        "eval_out_dir": safeget(meta, "paths.out_dir", ""),
        "eval_prompt_file": safeget(meta, "paths.prompt_file", ""),
        "eval_ref_dir": safeget(meta, "paths.ref_dir", ""),
        "eval_steps": cfg.get("steps", ""),
        "eval_guidance": cfg.get("guidance", ""),
        "eval_seeds": canon_seeds(cfg.get("seeds", [])),
        "eval_precision": cfg.get("precision", ""),
        "eval_height": cfg.get("height", ""),
        "eval_width": cfg.get("width", ""),
        "eval_dino_model": cfg.get("dino_model_name", ""),
        "n_images": safeget(summ, "n_images", ""),
        "latency_ms_mean": safeget(summ, "latency_ms.mean", ""),
        "vram_mb_mean": safeget(summ, "peak_vram_mb.mean", ""),
        "clip_t_mean": safeget(summ, "clip_t.mean", ""),
        "clip_i_mean": safeget(summ, "clip_i.mean", ""),
        "dino_i_mean": safeget(summ, "dino_i.mean", ""),
        "finished_at": safeget(meta, "finished_at", ""),
        "note": note or "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry_csv", required=True)
    parser.add_argument("--stage", required=True, choices=["train", "eval"])
    parser.add_argument("--run_meta", default="")
    parser.add_argument("--eval_meta", default="")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    fieldnames = [
        "stage",
        "run_id",
        "rank",
        "timestamp",
        "method",
        "base_model",
        "dataset_name",
        "subject",
        "model_output_dir",
        "max_train_steps",
        "learning_rate",
        "train_batch_size",
        "gradient_accumulation_steps",
        "resolution",
        "precision",
        "caption_column",
        "checkpointing_steps",
        "gpu",
        "cuda_version",
        "torch_version",
        "hostname",
        "eval_out_dir",
        "eval_prompt_file",
        "eval_ref_dir",
        "eval_steps",
        "eval_guidance",
        "eval_seeds",
        "eval_precision",
        "eval_height",
        "eval_width",
        "eval_dino_model",
        "n_images",
        "latency_ms_mean",
        "vram_mb_mean",
        "clip_t_mean",
        "clip_i_mean",
        "dino_i_mean",
        "finished_at",
        "note",
    ]

    rows = load_csv(args.registry_csv)

    if args.stage == "train":
        if not args.run_meta:
            raise SystemExit("ERROR: --run_meta required for stage=train")
        with open(args.run_meta, "r") as f:
            meta = json.load(f)
        new_row = build_train_row(meta, args.note)
        key_fields = ["stage", "run_id"]
    else:
        if not args.eval_meta:
            raise SystemExit("ERROR: --eval_meta required for stage=eval")
        with open(args.eval_meta, "r") as f:
            meta = json.load(f)
        new_row = build_eval_row(meta, args.note)
        key_fields = ["stage", "run_id", "eval_out_dir"]

    rows = upsert(rows, new_row, key_fields)
    write_csv(args.registry_csv, rows, fieldnames)

    print(f"[OK] Upserted {args.stage} row for run_id='{new_row.get('run_id', '')}'")
    print(f"[OK] Registry: {args.registry_csv}")


if __name__ == "__main__":
    main()