#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import open_clip
from PIL import Image
from diffusers import DiffusionPipeline, LCMScheduler, UNet2DConditionModel


def is_diffusers_model_dir(path):
    path = Path(path)
    if not path.is_dir():
        return False

    has_config = (path / "config.json").is_file()
    has_weights = any(
        (path / name).is_file()
        for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
    )
    return has_config and has_weights


def resolve_unet_dir(unet_dir, unet_subdir):
    base = Path(unet_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"UNet directory does not exist: {base}")

    if is_diffusers_model_dir(base):
        return str(base)

    candidate_names = ["unet_target", "unet"] if unet_subdir == "auto" else [unet_subdir]
    candidates = [base / name for name in candidate_names]

    for candidate in candidates:
        if is_diffusers_model_dir(candidate):
            return str(candidate)

    searched = "\n".join(f"  - {candidate}" for candidate in [base, *candidates])
    child_dirs = sorted(p.name for p in base.iterdir() if p.is_dir())
    child_dirs_str = ", ".join(child_dirs) if child_dirs else "(none)"
    raise OSError(
        "Could not find a diffusers UNet directory.\n"
        f"Requested path: {base}\n"
        f"Searched:\n{searched}\n"
        f"Available subdirectories: {child_dirs_str}"
    )


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    return (a * b).sum(dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--unet_dir", required=True)
    parser.add_argument("--unet_subdir", choices=["auto", "unet", "unet_target"], default="auto")
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=8.0)
    parser.add_argument("--seeds", nargs="+", default=[42])
    parser.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--compute_clip_t", action="store_true")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    img_dir = os.path.join(args.out_dir, "images")
    ensure_dir(img_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.precision]

    resolved_unet_dir = resolve_unet_dir(args.unet_dir, args.unet_subdir)
    print(f"[PIPELINE] Loading distilled UNet from {resolved_unet_dir}")
    unet = UNet2DConditionModel.from_pretrained(resolved_unet_dir, torch_dtype=dtype)

    print(f"[PIPELINE] Loading base pipeline from {args.base_model}")
    pipe = DiffusionPipeline.from_pretrained(
        args.base_model,
        unet=unet,
        torch_dtype=dtype,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    clip_model = None
    clip_preprocess = None
    clip_tokenizer = None

    if args.compute_clip_t:
        print("[CLIP] Loading open_clip ViT-L-14 (openai)")
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        clip_model.eval()
        clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")

    prompts = read_lines(args.prompt_file)

    rows = []
    for i, prompt in enumerate(prompts):
        for seed in args.seeds:
            g = torch.Generator(device=device.type).manual_seed(int(seed))
            t0 = time.time()
            image = pipe(
                prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=g,
            ).images[0]
            latency_ms = (time.time() - t0) * 1000.0

            clip_t = None
            if clip_model is not None:
                text_tokens = clip_tokenizer([prompt]).to(device)
                text_emb = clip_model.encode_text(text_tokens).float()

                img_tensor = clip_preprocess(image).unsqueeze(0).to(device)
                img_emb = clip_model.encode_image(img_tensor).float()

                clip_t = float(cosine_similarity(img_emb, text_emb).item())

            out_path = os.path.join(img_dir, f"p{i:03d}_seed{seed}.png")
            image.save(out_path)
            rows.append([prompt, seed, latency_ms, clip_t, out_path])

            if clip_t is None:
                print(f"[OK] {prompt[:50]} | seed={seed} | {latency_ms:.1f} ms")
            else:
                print(f"[OK] {prompt[:50]} | seed={seed} | {latency_ms:.1f} ms | clip_t={clip_t:.4f}")

    df = pd.DataFrame(rows, columns=["prompt", "seed", "latency_ms", "clip_t", "image_path"])
    df.to_csv(os.path.join(args.out_dir, "per_image.csv"), index=False)

    summary = {
        "n_images": int(len(df)),
        "latency_ms_mean": float(df["latency_ms"].mean()) if len(df) else 0.0,
        "clip_t_mean": float(df["clip_t"].dropna().mean()) if df["clip_t"].notna().any() else None,
        "finished_at": datetime.now().isoformat(),
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    meta = {
        "run_id": args.run_id,
        "method": "lcm",
        "timestamp": datetime.now().isoformat(),
        "paths": {
            "base_model": args.base_model,
            "unet_dir": resolved_unet_dir,
            "unet_dir_requested": args.unet_dir,
            "prompt_file": args.prompt_file,
            "out_dir": args.out_dir,
        },
        "config": {
            "steps": args.steps,
            "guidance": args.guidance,
            "seeds": args.seeds,
            "precision": args.precision,
            "compute_clip_t": args.compute_clip_t,
            "clip_model_name": "ViT-L-14" if args.compute_clip_t else None,
            "clip_pretrained": "openai" if args.compute_clip_t else None,
        },
        "summary": summary,
        "status": "finished",
    }

    with open(os.path.join(args.out_dir, "eval_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDONE")
    print(summary)


if __name__ == "__main__":
    main()