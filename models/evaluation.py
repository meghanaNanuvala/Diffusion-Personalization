#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
import pandas as pd

from diffusers import StableDiffusionPipeline
import open_clip
import timm
from timm.data import resolve_data_config, create_transform


# --------------------------
# Utils
# --------------------------

def read_lines(path):
    with open(path, "r") as f:
        return [l.strip() for l in f if l.strip()]


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now().isoformat()


# --------------------------
# Load Custom Diffusion
# --------------------------

def load_cd_pipeline(base_model, cd_dir, token, dtype, device):
    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype)

    print(f"[CD] Loading attn processors from {cd_dir}")

    cd_safe = os.path.join(cd_dir, "pytorch_custom_diffusion_weights.safetensors")
    cd_bin = os.path.join(cd_dir, "pytorch_custom_diffusion_weights.bin")

    if os.path.exists(cd_safe):
        pipe.unet.load_attn_procs(
            cd_dir,
            weight_name="pytorch_custom_diffusion_weights.safetensors",
        )
    elif os.path.exists(cd_bin):
        pipe.unet.load_attn_procs(
            cd_dir,
            weight_name="pytorch_custom_diffusion_weights.bin",
        )
    else:
        raise ValueError(
            f"No Custom Diffusion attn weights found in {cd_dir}. "
            f"Expected pytorch_custom_diffusion_weights.safetensors or .bin"
        )

    # load learned token embedding
    token_bin = os.path.join(cd_dir, f"{token}.bin")
    token_safe = os.path.join(cd_dir, f"{token}.safetensors")

    if os.path.exists(token_bin):
        pipe.load_textual_inversion(token_bin, token=token)
    elif os.path.exists(token_safe):
        pipe.load_textual_inversion(token_safe, token=token)
    else:
        raise ValueError(f"No embedding found for {token}")

    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


# --------------------------
# Metrics
# --------------------------

class Metrics:
    def __init__(self, device):
        self.device = device

        # CLIP
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")

        # DINO
        self.dino = timm.create_model("vit_small_patch14_dinov2", pretrained=True).to(device)
        self.dino.eval()
        cfg = resolve_data_config({}, model=self.dino)
        self.dino_tf = create_transform(**cfg)

    def clip_text(self, texts):
        tok = self.tokenizer(texts).to(self.device)
        return self.clip_model.encode_text(tok).float()

    def clip_img(self, imgs):
        x = torch.stack([self.clip_preprocess(i).to(self.device) for i in imgs])
        return self.clip_model.encode_image(x).float()

    def dino_img(self, imgs):
        x = torch.stack([self.dino_tf(i).to(self.device) for i in imgs])
        f = self.dino.forward_features(x)

        # timm models can return dict or tensor
        if isinstance(f, dict):
            if "x_norm_clstoken" in f:
                out = f["x_norm_clstoken"]          # [B, C]
            elif "x_prenorm" in f:
                out = f["x_prenorm"]                # [B, N, C]
            elif "x" in f:
                out = f["x"]                        # [B, N, C]
            else:
                # fallback: first tensor value in dict
                out = next(v for v in f.values() if torch.is_tensor(v))
        else:
            out = f

        # Reduce to one vector per image
        if out.ndim == 3:
            # token sequence: take CLS token if available, otherwise mean pool
            out = out[:, 0, :]
        elif out.ndim == 4:
            # feature map: global average pool
            out = out.mean(dim=(2, 3))

        return out.float()

    @staticmethod
    def cos(a, b):
        a = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
        sim = (a * b).sum(dim=-1)
        if sim.ndim > 1:
            sim = sim.mean(dim=-1)
        return sim


# --------------------------
# Main
# --------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_id", required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--cd_dir", required=True)
    parser.add_argument("--modifier_token", required=True)

    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ref_dir", required=True)

    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seeds", nargs="+", default=[42])
    parser.add_argument("--precision", default="bf16")

    args = parser.parse_args()

    ensure_dir(args.out_dir)
    img_dir = os.path.join(args.out_dir, "images")
    ensure_dir(img_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    # -------- load pipeline --------
    pipe = load_cd_pipeline(
        args.base_model,
        args.cd_dir,
        args.modifier_token,
        dtype,
        device,
    )

    # -------- load prompts --------
    prompts = read_lines(args.prompt_file)

    # -------- metrics --------
    M = Metrics(device)
    text_emb = M.clip_text(prompts)

    ref_imgs = [Image.open(p).convert("RGB") for p in Path(args.ref_dir).glob("*")]
    clip_ref = M.clip_img(ref_imgs).mean(0, keepdim=True)
    dino_ref = M.dino_img(ref_imgs).mean(0, keepdim=True)

    rows = []

    # -------- generation loop --------
    for i, prompt in enumerate(prompts):
        for seed in args.seeds:
            g = torch.Generator(device=device).manual_seed(int(seed))

            t0 = time.time()
            img = pipe(
                prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=g,
            ).images[0]
            latency = (time.time() - t0) * 1000

            img_path = os.path.join(img_dir, f"{i}_{seed}.png")
            img.save(img_path)

            clip_i = M.clip_img([img])
            clip_t = float(M.cos(clip_i, text_emb[i:i + 1]).item())
            clip_img_sim = float(M.cos(clip_i, clip_ref).item())

            dino_i = M.dino_img([img])
            dino_sim = float(M.cos(dino_i, dino_ref).item())

            rows.append([prompt, seed, latency, clip_t, clip_img_sim, dino_sim])

            print(f"{prompt[:40]} | CLIP-T {clip_t:.3f} | DINO {dino_sim:.3f}")

    df = pd.DataFrame(
        rows,
        columns=["prompt", "seed", "latency", "clip_t", "clip_i", "dino_i"]
    )

    df.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)

    summary = {
        "clip_t_mean": float(df["clip_t"].mean()),
        "clip_i_mean": float(df["clip_i"].mean()),
        "dino_i_mean": float(df["dino_i"].mean()),
        "latency_ms_mean": float(df["latency"].mean()),
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # -------- eval meta --------
    meta = {
        "run_id": args.run_id,
        "method": "cd",
        "timestamp": now(),
        "config": vars(args),
        "summary": summary,
    }

    with open(os.path.join(args.out_dir, "eval_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDONE")
    print(summary)


if __name__ == "__main__":
    main()