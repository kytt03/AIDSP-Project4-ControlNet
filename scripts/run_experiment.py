from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFont

from src.config import DEFAULT_NEGATIVE_PROMPT, ModelConfig, OUTPUT_DIR
from src.pipeline import ControlNetGenerator, save_image
from src.preprocess import canny_image, sketch_to_control


def image_grid(images: List[Image.Image], labels: List[str], cols: int = 2) -> Image.Image:
    if not images:
        raise ValueError("No images to compose")
    width, height = images[0].size
    label_h = 36
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * width, rows * (height + label_h)), "white")
    draw = ImageDraw.Draw(grid)
    for idx, image in enumerate(images):
        x = (idx % cols) * width
        y = (idx // cols) * (height + label_h)
        draw.text((x + 8, y + 8), labels[idx], fill=(0, 0, 0))
        grid.paste(image, (x, y + label_h))
    return grid


def parse_values(raw: str, cast):
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 4 parameter ablations")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", choices=["canny", "sketch"], default="canny")
    parser.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--controlnet-model", default="lllyasviel/sd-controlnet-canny")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--steps", default="10,20,30")
    parser.add_argument("--cfg", default="3,7.5,12")
    parser.add_argument("--weights", default="0.3,0.7,1.0,1.5")
    parser.add_argument("--scheduler", default="DDIM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()

    config = ModelConfig(
        base_model=args.base_model,
        controlnet_model=args.controlnet_model,
        lora_path=args.lora_path,
        device=args.device,
        dtype=args.dtype,
        enable_cpu_offload=args.cpu_offload,
        width=args.width,
        height=args.height,
    )
    generator = ControlNetGenerator(config)
    input_image = Image.open(args.input).convert("RGB")
    if args.mode == "canny":
        control = canny_image(input_image, width=args.width, height=args.height)
    else:
        control = sketch_to_control(input_image, width=args.width, height=args.height)

    run_dir = OUTPUT_DIR / f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_image(control, "control.png", run_dir)

    rows = []
    generated = []
    labels = []

    settings = []
    for steps in parse_values(args.steps, int):
        settings.append((steps, 7.5, 1.0, f"steps={steps}"))
    for cfg in parse_values(args.cfg, float):
        settings.append((20, cfg, 1.0, f"cfg={cfg}"))
    for weight in parse_values(args.weights, float):
        settings.append((20, 7.5, weight, f"weight={weight}"))

    for idx, (steps, cfg, weight, label) in enumerate(settings, 1):
        image, meta = generator.generate(
            control_image=control,
            prompt=args.prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            steps=steps,
            cfg_scale=cfg,
            controlnet_weight=weight,
            scheduler=args.scheduler,
            seed=args.seed,
        )
        filename = f"{idx:02d}_{label.replace('=', '_')}.png"
        save_image(image, filename, run_dir)
        meta["file"] = filename
        meta["ablation"] = label
        rows.append(meta)
        generated.append(image)
        labels.append(f"{label} | {meta['latency_sec']}s")

    grid = image_grid(generated, labels, cols=2)
    save_image(grid, "ablation_grid.png", run_dir)

    csv_path = run_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    (run_dir / "metadata.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved experiment to {run_dir}")


if __name__ == "__main__":
    main()
