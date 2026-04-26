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
import torch.nn as nn
import open_clip
from PIL import Image
from diffusers import StableDiffusionPipeline


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


@torch.inference_mode()
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    return (a * b).sum(dim=-1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    @torch.no_grad()
    def forward(self, embed):
        return self.layers(embed)


class AestheticScorer(torch.nn.Module):
    def __init__(self, dtype=torch.float32, model_path=None):
        super().__init__()
        import os
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        from transformers import CLIPModel, CLIPProcessor

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.mlp = MLP()

        model_id = "trl-lib/ddpo-aesthetic-predictor"
        model_filename = "aesthetic-model.pth"

        try:
            cached_path = hf_hub_download(model_id, model_filename)
        except EntryNotFoundError:
            if model_path is None:
                raise
            cached_path = os.path.join(model_path, model_filename)

        state_dict = torch.load(cached_path, map_location=torch.device("cpu"), weights_only=True)
        self.mlp.load_state_dict(state_dict)
        self.dtype = dtype
        self.eval()

    @torch.no_grad()
    def __call__(self, images):
        device = next(self.parameters()).device
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=self.dtype)

        embed = self.clip.get_image_features(pixel_values=pixel_values)
        if hasattr(embed, "pooler_output"):
            embed = embed.pooler_output
        elif hasattr(embed, "image_embeds"):
            embed = embed.image_embeds
        elif isinstance(embed, tuple):
            embed = embed[0]

        embed = embed / torch.linalg.vector_norm(embed, dim=-1, keepdim=True)
        return self.mlp(embed).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seeds", nargs="+", default=["42"])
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

    prompts = read_lines(args.prompt_file)

    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
    )

    lora_path = os.path.join(args.model_dir, "pytorch_lora_weights.safetensors")
    if os.path.exists(lora_path):
        pipe.load_lora_weights(args.model_dir, weight_name="pytorch_lora_weights.safetensors")

    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    aesthetic_scorer = AestheticScorer(dtype=torch.float32).to(device)

    clip_model = None
    clip_preprocess = None
    clip_tokenizer = None
    if args.compute_clip_t:
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        clip_model.eval()
        clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")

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

            aesthetic_score = float(aesthetic_scorer([image])[0].item())

            clip_t = None
            if clip_model is not None:
                text_tokens = clip_tokenizer([prompt]).to(device)
                text_emb = clip_model.encode_text(text_tokens).float()

                img_tensor = clip_preprocess(image).unsqueeze(0).to(device)
                img_emb = clip_model.encode_image(img_tensor).float()

                clip_t = float(cosine_similarity(img_emb, text_emb).item())

            out_path = os.path.join(img_dir, f"p{i:03d}_seed{seed}.png")
            image.save(out_path)

            rows.append([prompt, seed, latency_ms, aesthetic_score, clip_t, out_path])

            print(
                f"[OK] {prompt[:50]} | seed={seed} | "
                f"{latency_ms:.1f} ms | aesthetic={aesthetic_score:.4f} | clip_t={clip_t}"
            )

    df = pd.DataFrame(
        rows,
        columns=["prompt", "seed", "latency_ms", "aesthetic_score", "clip_t", "image_path"]
    )
    df.to_csv(os.path.join(args.out_dir, "per_image.csv"), index=False)

    summary = {
        "n_images": int(len(df)),
        "latency_ms_mean": float(df["latency_ms"].mean()) if len(df) else 0.0,
        "aesthetic_score_mean": float(df["aesthetic_score"].mean()) if len(df) else None,
        "clip_t_mean": float(df["clip_t"].dropna().mean()) if df["clip_t"].notna().any() else None,
        "finished_at": datetime.now().isoformat(),
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    meta = {
        "run_id": args.run_id,
        "method": "ddpo",
        "timestamp": datetime.now().isoformat(),
        "paths": {
            "model_dir": args.model_dir,
            "prompt_file": args.prompt_file,
            "out_dir": args.out_dir,
            "base_model": args.base_model,
        },
        "config": {
            "steps": args.steps,
            "guidance": args.guidance,
            "seeds": args.seeds,
            "precision": args.precision,
            "compute_clip_t": args.compute_clip_t,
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