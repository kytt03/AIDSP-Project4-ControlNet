# Project 4: ControlNet Diffusion Studio

This project implements a controllable image generation demo for Project 4:

**Stable Diffusion + ControlNet Canny / Sketch-to-Image with diffusion parameter analysis and Jetson Xavier deployment.**

The system takes an input image or sketch, converts it into a control image, then generates an output image guided by both the visual structure and a text prompt.

## Features

- Canny Edge-to-Image mode
- Sketch-to-Image mode
- Stable Diffusion + ControlNet inference
- Adjustable steps, CFG scale, ControlNet weight, scheduler, and seed
- Optional LoRA loading
- Gradio web demo for presentation
- Batch ablation script for report figures and latency tables
- Jetson Xavier setup guide

## Project Structure

```text
app.py                         Gradio demo
src/config.py                  Shared config
src/preprocess.py              Canny and sketch preprocessing
src/pipeline.py                Stable Diffusion + ControlNet pipeline
scripts/run_experiment.py      Parameter ablation runner
scripts/check_environment.py   CUDA and PyTorch check
Dockerfile.jetson              Jetson Xavier Docker image
docs/report_outline.md         Presentation outline
docs/jetson_xavier_setup.md    Jetson Xavier deployment guide
docs/docker_xavier.md          Jetson Xavier Docker guide
outputs/                       Generated images and metrics
```

## Quick Start on PC

Create an environment, install a PyTorch build that matches your CUDA/CPU setup,
then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

If your CUDA version is different, use the official PyTorch install command for
your machine before installing `requirements.txt`.

Run the demo:

```bash
python app.py --device cuda --dtype float16
```

Open:

```text
http://localhost:7860
```

If GPU memory is limited:

```bash
python app.py --device cuda --dtype float16 --cpu-offload --width 384 --height 384
```

## Run Parameter Analysis

```bash
python scripts/run_experiment.py \
  --input assets/example_input.jpg \
  --prompt "a cozy wooden cabin in a snowy forest, realistic, warm light" \
  --steps 10,20,30,50 \
  --cfg 3,7.5,12 \
  --weights 0.3,0.7,1.0,1.5
```

The script saves:

- `outputs/experiment_*/control.png`
- `outputs/experiment_*/ablation_grid.png`
- `outputs/experiment_*/metrics.csv`
- `outputs/experiment_*/metadata.json`

## Model Choices

Default models:

- Base model: `runwayml/stable-diffusion-v1-5`
- ControlNet: `lllyasviel/sd-controlnet-canny`

These are widely used Stable Diffusion 1.5 models and are more realistic to run on Jetson Xavier than SDXL.

## Report Focus

The report should emphasize that this is not only text-to-image generation. It is conditional generation controlled by both:

- Text semantics from the prompt
- Visual structure from Canny edge or sketch conditioning

Recommended experiments:

- Steps: `10, 20, 30, 50`
- CFG scale: `3, 7.5, 12`
- ControlNet weight: `0.3, 0.7, 1.0, 1.5`
- Scheduler: `DDIM`, `Euler`, `DPM-Solver`
- Seed: same prompt and control image, different random seeds

## Jetson Xavier

See [docs/jetson_xavier_setup.md](docs/jetson_xavier_setup.md).

Docker deployment:

```bash
./scripts/docker_build_jetson.sh
./scripts/docker_run_jetson.sh
```

See [docs/docker_xavier.md](docs/docker_xavier.md).
