#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation runner for subject personalization (DB/LoRA):
- Generates images for a fixed set of prompts × seeds
- Logs per-image latency (ms), peak VRAM (MB)
- Computes CLIP-T (text-image), CLIP-I (image-image vs subject refs), DINO-I (image-image vs subject refs)
- Writes per_image.csv, summary.json, manifest.json, eval_meta.json
- Saves images with seed in filename

Required pkgs (same env as training):
  pip install --upgrade diffusers transformers accelerate safetensors pillow timm open-clip-torch pandas numpy
"""

import argparse, os, json, time, sys, hashlib, platform, csv
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import torch
import numpy as np
import pandas as pd
from PIL import Image

from diffusers import StableDiffusionPipeline
import timm
from timm.data import resolve_data_config, create_transform
import open_clip


# --------------------------
# Utilities
# --------------------------

def read_lines(path: str) -> List[str]:
    with open(path, "r") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def sha_of_path(p: str) -> str:
    try:
        st = os.stat(p)
        return f"{int(st.st_mtime)}_{st.st_size}"
    except Exception:
        return "na"

def cuda_mem_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0

def reset_cuda_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

def now_ts():
    return datetime.now().strftime("%Y-%m-%d-%H%M%S")


# --------------------------
# Metrics: CLIP & DINO
# --------------------------

class MetricBackends:
    def __init__(
        self,
        device: torch.device,
        clip_model_name: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        dino_model_name: str = "vit_small_patch14_dinov2",
    ):
        self.device = device

        # ---- CLIP (open_clip) ----
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained, device=device
        )
        self.clip_model.eval()
        self.clip_tokenizer = open_clip.get_tokenizer(clip_model_name)

        # Infer CLIP image size robustly (Normalize has no .size)
        img_size = getattr(self.clip_model.visual, "image_size", None)
        if isinstance(img_size, (tuple, list)):
            self.clip_img_size = int(img_size[0])
        elif isinstance(img_size, int):
            self.clip_img_size = img_size
        else:
            self.clip_img_size = 224
            for t in getattr(self.clip_preprocess, "transforms", []):
                s = getattr(t, "size", None)
                if s is not None:
                    self.clip_img_size = int(s[0] if isinstance(s, (tuple, list)) else s)
                    break

        # ---- DINO (timm) ----
        self.dino_model_name = dino_model_name
        self.dino_model = timm.create_model(dino_model_name, pretrained=True).to(device)
        self.dino_model.eval()

        # Auto-configure preprocessing for this model (handles 518 vs 224, etc.)
        dino_cfg = resolve_data_config({}, model=self.dino_model)
        self.dino_transform = create_transform(**dino_cfg)

        # Keep these for logging
        inp_size = dino_cfg.get("input_size", (3, 224, 224))
        self.dino_img_size = int(inp_size[-1])
        mean = dino_cfg.get("mean", (0.485, 0.456, 0.406))
        std  = dino_cfg.get("std",  (0.229, 0.224, 0.225))
        self.dino_mean = torch.tensor(mean, device=device).view(3, 1, 1)
        self.dino_std  = torch.tensor(std,  device=device).view(3, 1, 1)

    @torch.inference_mode()
    def clip_text_embeds(self, texts: List[str]) -> torch.Tensor:
        tok = self.clip_tokenizer(texts).to(self.device)
        return self.clip_model.encode_text(tok).float()

    @torch.inference_mode()
    def clip_image_embeds(self, pil_images: List[Image.Image]) -> torch.Tensor:
        imgs = torch.stack([self.clip_preprocess(img).to(self.device) for img in pil_images], dim=0)
        return self.clip_model.encode_image(imgs).float()

    @torch.inference_mode()
    def dino_image_embeds(self, pil_images: List[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.dino_transform(img).to(self.device) for img in pil_images], dim=0)
        feats = self.dino_model.forward_features(batch)

        if isinstance(feats, dict):
            pick = None
            for k in ("x_norm_clstoken", "pre_logits", "head", "global_pool", "avgpool", "last_feat"):
                if k in feats and torch.is_tensor(feats[k]):
                    pick = feats[k]
                    break
            if pick is None:
                parts = [v.flatten(1) for v in feats.values() if torch.is_tensor(v)]
                out = torch.cat(parts, dim=1) if parts else torch.zeros((batch.size(0), 0), device=batch.device)
            else:
                out = pick
        else:
            out = feats

        if out.ndim == 3:
            out = out[:, 0, :]
        elif out.ndim == 4:
            out = out.mean(dim=(2, 3))

        return out.float()

    @staticmethod
    def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
        return (a * b).sum(dim=-1)


def compute_subject_reference_embeds(ref_dir: str, mb: MetricBackends) -> Dict[str, Any]:
    ref_paths = sorted([str(p) for p in Path(ref_dir).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if not ref_paths:
        raise FileNotFoundError(f"No reference images found in {ref_dir}")
    imgs = [Image.open(p).convert("RGB") for p in ref_paths]
    clip_ref = mb.clip_image_embeds(imgs).mean(dim=0, keepdim=True)
    dino_ref = mb.dino_image_embeds(imgs).mean(dim=0, keepdim=True)
    return {"clip_ref": clip_ref, "dino_ref": dino_ref, "ref_paths": ref_paths}


# --------------------------
# Main eval
# --------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, default="", help="Training run id, e.g., db_dog_3img_400steps")
    parser.add_argument("--model_or_repo", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--ref_dir", type=str, default="")
    parser.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--save_grid", action="store_true")
    parser.add_argument("--dino_model_name", type=str, default="vit_small_patch14_dinov2")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    img_dir_in = os.path.join(args.out_dir, "images", "in_subject")
    ensure_dir(img_dir_in)

    # --- manifest ---
    manifest = {
        "started_at": datetime.now().isoformat(),
        "model_or_repo": args.model_or_repo,
        "prompt_file": args.prompt_file,
        "steps": args.steps,
        "guidance": args.guidance,
        "seeds": args.seeds,
        "ref_dir": args.ref_dir,
        "precision": args.precision,
        "height": args.height,
        "width": args.width,
        "host": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
    }

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[INIT] Wrote {manifest_path}", flush=True)

    # --- write eval_meta.json early ---
    eval_meta = {
		"run_id": args.run_id,
        "eval_id": f"eval_{args.steps}steps_g{args.guidance}_seeds{'-'.join(map(str,args.seeds))}_{now_ts()}",
        "timestamp": datetime.now().isoformat(),
        "paths": {
            "model_dir": args.model_or_repo,
            "out_dir": args.out_dir,
            "prompt_file": args.prompt_file,
            "ref_dir": args.ref_dir,
        },
        "config": {
            "steps": args.steps,
            "guidance": args.guidance,
            "seeds": args.seeds,
            "precision": args.precision,
            "height": args.height,
            "width": args.width,
            "dino_model_name": args.dino_model_name,
        },
        "status": "running",
    }
    eval_meta_path = os.path.join(args.out_dir, "eval_meta.json")
    with open(eval_meta_path, "w") as f:
        json.dump(eval_meta, f, indent=2)
    print(f"[INIT] Wrote {eval_meta_path}", flush=True)

    # --- setup ---
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    pipe = StableDiffusionPipeline.from_pretrained(args.model_or_repo, torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    prompts = read_lines(args.prompt_file)
    if not prompts:
        print("No prompts found, exiting.")
        return

    mb = MetricBackends(device=device, dino_model_name=args.dino_model_name)
    print(f"[CLIP] size ~{mb.clip_img_size}; [DINO] {args.dino_model_name} expects {mb.dino_img_size}x{mb.dino_img_size}", flush=True)

    clip_text_embeds = mb.clip_text_embeds(prompts)
    have_refs = bool(args.ref_dir)
    if have_refs:
        refs = compute_subject_reference_embeds(args.ref_dir, mb)
        clip_ref, dino_ref = refs["clip_ref"], refs["dino_ref"]

    metrics_dir = os.path.join(args.out_dir, "metrics")
    ensure_dir(metrics_dir)
    per_image_csv = os.path.join(metrics_dir, "per_image.csv")
    with open(per_image_csv, "w", newline="") as f:
        csv.writer(f).writerow(["prompt_idx", "prompt", "seed", "latency_ms", "peak_vram_mb", "clip_t", "clip_i", "dino_i", "image_path"])

    # --- generation loop ---
    all_rows = []
    for p_idx, prompt in enumerate(prompts):
        for seed in args.seeds:
            generator = torch.Generator(device=device.type).manual_seed(int(seed))
            reset_cuda_peak()
            t0 = time.perf_counter()
            out = pipe(prompt, num_inference_steps=args.steps, guidance_scale=args.guidance,
                       generator=generator, height=args.height, width=args.width)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            peak_mb = cuda_mem_mb()

            img = out.images[0]
            clip_img = mb.clip_image_embeds([img])
            clip_txt = clip_text_embeds[p_idx:p_idx+1, :]
            clip_t = float(MetricBackends.cosine(clip_img, clip_txt).item())

            clip_i, dino_i = float("nan"), float("nan")
            if have_refs:
                clip_i = float(MetricBackends.cosine(clip_img, clip_ref).item())
                dino_emb = mb.dino_image_embeds([img])
                dino_i = float(MetricBackends.cosine(dino_emb, dino_ref).item())

            fname = f"p{p_idx:03d}_seed{seed}.png"
            out_path = os.path.join(img_dir_in, "_".join(prompt.split())[:80] + "_" + fname)
            img.save(out_path)

            row = [p_idx, prompt, seed, latency_ms, peak_mb, clip_t, clip_i, dino_i, out_path]
            with open(per_image_csv, "a", newline="") as f:
                csv.writer(f).writerow(row)
            all_rows.append(row)
            print(f"[OK] {prompt[:30]} | seed={seed} | clipT={clip_t:.3f} | clipI={clip_i:.3f} | dinoI={dino_i:.3f}", flush=True)

    df = pd.DataFrame(all_rows, columns=["prompt_idx", "prompt", "seed", "latency_ms", "peak_vram_mb", "clip_t", "clip_i", "dino_i", "image_path"])
    summary = {
        "n_images": len(df),
        "latency_ms": {"mean": float(df["latency_ms"].mean())},
        "peak_vram_mb": {"mean": float(df["peak_vram_mb"].mean())},
        "clip_t": {"mean": float(df["clip_t"].mean())},
        "clip_i": {"mean": float(df["clip_i"].mean())},
        "dino_i": {"mean": float(df["dino_i"].mean())},
    }
    with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # --- update eval_meta ---
    try:
        with open(eval_meta_path, "r") as f:
            meta = json.load(f)
        meta.update({"status": "finished", "summary": summary, "finished_at": datetime.now().isoformat()})
        with open(eval_meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[DONE] Updated {eval_meta_path} with summary", flush=True)
    except Exception as e:
        print(f"[WARN] Could not update eval_meta.json: {e}", flush=True)

    print("\n=== DONE ===")
    print(f"Wrote: {per_image_csv}")
    print(f"Wrote: {os.path.join(metrics_dir,'summary.json')}")
    print(f"Wrote: {eval_meta_path}")


    # --- finalize manifest with summary and finished_at ---
    try:
        with open(manifest_path, "r") as f:
            m = json.load(f)
    except Exception:
        m = manifest  # fallback if file somehow missing

    m.update({
        "finished_at": datetime.now().isoformat(),
        "summary": summary,
        # optional: versions for reproducibility
        "diffusers_version": __import__("diffusers").__version__,
        "transformers_version": __import__("transformers").__version__,
        "open_clip_version": getattr(open_clip, "__version__", "n/a"),
        "timm_version": timm.__version__,
    })
    with open(manifest_path, "w") as f:
        json.dump(m, f, indent=2)
    print(f"[DONE] Updated {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

