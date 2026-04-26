#!/usr/bin/env python3
"""TI eval — generates images + computes DINO/CLIP + writes eval_meta.json"""

import argparse, os, json, time, datetime
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# ========= ARGS =========
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_id",        required=True)
    p.add_argument("--model_base",    required=True)
    p.add_argument("--ti_dir",        required=True)
    p.add_argument("--out_dir",       required=True)
    p.add_argument("--prompt_file",   required=True)
    p.add_argument("--ref_dir",       required=True)
    p.add_argument("--steps",         type=int,   default=30)
    p.add_argument("--guidance",      type=float, default=6.0)
    p.add_argument("--seeds",         type=int,   nargs="+", default=[42])
    p.add_argument("--precision",     default="bf16")
    p.add_argument("--dino_model_name", default="vit_small_patch14_dinov2")
    p.add_argument("--num_vectors",   type=int,   default=1)
    return p.parse_args()

# ========= METRICS =========
def load_clip():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval().cuda()
    return model, preprocess, tokenizer

def load_dino(model_name):
    import timm
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().cuda()
    return model

def get_dino_transforms(model_name):
    import timm
    data_cfg = timm.data.resolve_model_data_config(
        timm.create_model(model_name, pretrained=False))
    return timm.data.create_transform(**data_cfg, is_training=False)

def clip_i_score(clip_model, preprocess, gen_img, ref_imgs):
    import torch.nn.functional as F
    gen_t  = preprocess(gen_img).unsqueeze(0).cuda()
    scores = []
    with torch.no_grad():
        gen_feat = clip_model.encode_image(gen_t)
        for r in ref_imgs:
            ref_t = preprocess(r).unsqueeze(0).cuda()
            ref_feat = clip_model.encode_image(ref_t)
            scores.append(F.cosine_similarity(gen_feat, ref_feat).item())
    return float(np.mean(scores))

def clip_t_score(clip_model, preprocess, tokenizer, gen_img, prompt):
    import torch.nn.functional as F
    img_t = preprocess(gen_img).unsqueeze(0).cuda()
    tok   = tokenizer([prompt]).cuda()
    with torch.no_grad():
        img_feat  = clip_model.encode_image(img_t)
        text_feat = clip_model.encode_text(tok)
        score = F.cosine_similarity(img_feat, text_feat).item()
    return score

def dino_i_score(dino_model, transforms, gen_img, ref_imgs):
    import torch.nn.functional as F
    gen_t = transforms(gen_img).unsqueeze(0).cuda()
    scores = []
    with torch.no_grad():
        gen_feat = dino_model(gen_t)
        for r in ref_imgs:
            ref_t = transforms(r).unsqueeze(0).cuda()
            ref_feat = dino_model(ref_t)
            scores.append(F.cosine_similarity(gen_feat, ref_feat).item())
    return float(np.mean(scores))

# ========= MAIN =========
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    # Load prompts
    prompts = [l.strip() for l in open(args.prompt_file) if l.strip()]

    # Load ref images
    ref_imgs = [Image.open(os.path.join(args.ref_dir, f)).convert("RGB")
                for f in sorted(os.listdir(args.ref_dir))
                if f.lower().endswith((".jpg",".jpeg",".png"))]

    # Load pipeline
    print("Loading base model + TI embedding...")
    pipe = StableDiffusionPipeline.from_pretrained(args.model_base, torch_dtype=dtype).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_textual_inversion(args.ti_dir)

    # Load metrics
    print("Loading CLIP + DINO...")
    clip_model, clip_prep, clip_tok = load_clip()
    dino_model   = load_dino(args.dino_model_name)
    dino_transforms = get_dino_transforms(args.dino_model_name)

    # Generate + score
    results = []
    for seed in args.seeds:
        for i, prompt in enumerate(prompts):
            t0 = time.time()
            image = pipe(
                prompt,
                negative_prompt="blurry, low quality, watermark, text",
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=torch.Generator("cuda").manual_seed(seed)
            ).images[0]
            latency_ms = (time.time() - t0) * 1000

            vram_mb = torch.cuda.max_memory_allocated() / 1e6

            fname = f"prompt{i+1}_seed{seed}.png"
            image.save(os.path.join(args.out_dir, fname))

            ct = clip_t_score(clip_model, clip_prep, clip_tok, image, prompt)
            ci = clip_i_score(clip_model, clip_prep, image, ref_imgs)
            di = dino_i_score(dino_model, dino_transforms, image, ref_imgs)

            results.append({
                "prompt": prompt,
                "seed": seed,
                "file": fname,
                "latency_ms": latency_ms,
                "peak_vram_mb": vram_mb,
                "clip_t": ct,
                "clip_i": ci,
                "dino_i": di
            })
            print(f"[seed={seed} prompt={i+1}] clip_t={ct:.4f} clip_i={ci:.4f} dino_i={di:.4f}")

    # Summary
    def mean(key): return float(np.mean([r[key] for r in results]))

    eval_id = f"eval_{args.steps}steps_g{args.guidance}_seeds{'_'.join(map(str,args.seeds))}_{Path(args.out_dir).name}"

    eval_meta = {
        "run_id":      args.run_id,
        "eval_id":     eval_id,
        "timestamp":   datetime.datetime.now().isoformat(),
        "finished_at": datetime.datetime.now().isoformat(),
        "method":      "ti",
        "num_vectors": args.num_vectors,
        "paths": {
            "model_base":  args.model_base,
            "ti_dir":      args.ti_dir,
            "out_dir":     args.out_dir,
            "prompt_file": args.prompt_file,
            "ref_dir":     args.ref_dir
        },
        "config": {
            "steps":          args.steps,
            "guidance":       args.guidance,
            "seeds":          args.seeds,
            "precision":      args.precision,
            "height":         512,
            "width":          512,
            "dino_model_name": args.dino_model_name
        },
        "per_image": results,
        "summary": {
            "n_images":      len(results),
            "latency_ms":    {"mean": mean("latency_ms")},
            "peak_vram_mb":  {"mean": mean("peak_vram_mb")},
            "clip_t":        {"mean": mean("clip_t")},
            "clip_i":        {"mean": mean("clip_i")},
            "dino_i":        {"mean": mean("dino_i")}
        }
    }

    meta_path = os.path.join(args.out_dir, "eval_meta.json")
    with open(meta_path, "w") as f:
        json.dump(eval_meta, f, indent=2)
    print(f"\nSaved eval_meta.json → {meta_path}")
    print(f"CLIP-T: {mean('clip_t'):.4f} | CLIP-I: {mean('clip_i'):.4f} | DINO-I: {mean('dino_i'):.4f}")

if __name__ == "__main__":
    main()