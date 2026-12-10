# Jetson Xavier Deployment Guide

This guide targets Jetson Xavier / Xavier NX. It also works as a general Jetson deployment guide, but the default settings are conservative for Xavier.

## 1. Check JetPack and CUDA

```bash
cat /etc/nv_tegra_release
nvcc --version
python3 --version
```

## 2. Create Environment

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libopenblas-dev libopencv-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

## 3. Install PyTorch for Jetson

Install the NVIDIA Jetson PyTorch wheel that matches your JetPack version.

NVIDIA usually publishes the current command here:

```text
https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
```

After installing PyTorch and torchvision, verify CUDA:

```bash
python scripts/check_environment.py
```

Expected:

```text
CUDA available: True
GPU: Xavier
```

## 4. Install Project Dependencies

```bash
pip install -r requirements-jetson.txt
```

## 5. Hugging Face Model Access

If the model download requires login:

```bash
pip install huggingface_hub
huggingface-cli login
```

To avoid downloading during the live demo, run the app once before presentation while connected to the internet.

## 6. Run the Demo

Recommended first run:

```bash
python app.py --device cuda --dtype float16 --width 384 --height 384 --cpu-offload
```

If memory is stable on AGX Xavier, you can try 512x512:

```bash
python app.py --device cuda --dtype float16 --width 512 --height 512
```

Open from another device on the same network:

```text
http://JETSON_IP:7860
```

## 7. Performance Tips

- Use Stable Diffusion 1.5 instead of SDXL.
- Use `float16`.
- Use `384x384` for the live demo.
- Use `12` to `15` steps for the live demo, then use `20` steps only if latency is acceptable.
- Keep ControlNet weight around `0.7` to `1.0`.
- Pre-download models before the presentation.
- Save one known-good input image and prompt in `assets/`.

## 8. Demo Script

1. Upload a building, car, or room image.
2. Use Canny Edge mode.
3. Prompt: `a futuristic sports car, cyberpunk city, high detail`.
4. Generate with `steps=15`, `CFG=7.5`, `weight=1.0`.
5. Change ControlNet weight to `0.3` and show structure becomes weaker.
6. Change weight to `1.5` and show stronger structure but less freedom.
7. Explain latency from the metadata box.

## 9. Troubleshooting

Out of memory:

```bash
python app.py --device cuda --dtype float16 --width 384 --height 384 --cpu-offload
```

Slow first generation:

- The first run loads models and compiles kernels.
- Run one warm-up generation before presentation.

Model download fails:

- Login with `huggingface-cli login`.
- Check internet access.
- Pre-download on PC and copy the Hugging Face cache to Jetson.
