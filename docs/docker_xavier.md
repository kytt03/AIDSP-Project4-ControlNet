# Docker on Jetson Xavier

Yes, this project can run on Jetson Xavier with Docker. The important rule is:

**The Docker base image must match the JetPack/L4T version installed on the Xavier.**

## 1. Check Xavier JetPack/L4T Version

Run on Xavier:

```bash
cat /etc/nv_tegra_release
```

Your Xavier may output something like:

```text
R35 (release), REVISION: 3.1
```

For that case, use an L4T R35.3.1 PyTorch image such as:

```text
nvcr.io/nvidia/l4t-pytorch:r35.3.1-pth2.0-py3
```

If your Xavier uses a different JetPack version, change `BASE_IMAGE` when building.

## 2. Build Image on Xavier

```bash
cd ~/project4
chmod +x scripts/docker_build_jetson.sh scripts/docker_run_jetson.sh
./scripts/docker_build_jetson.sh
```

If your JetPack/L4T version is different:

```bash
BASE_IMAGE=nvcr.io/nvidia/l4t-pytorch:YOUR_MATCHING_TAG ./scripts/docker_build_jetson.sh
```

## 3. Run Demo Container

```bash
./scripts/docker_run_jetson.sh
```

Open from another computer on the same network:

```text
http://XAVIER_IP:7860
```

## 4. Why Mount Cache and Outputs?

The run script mounts:

- `outputs/` so generated images stay on the Xavier after the container exits.
- `.cache/huggingface/` so Stable Diffusion and ControlNet models do not download again every run.

## 5. Recommended Live Demo Settings

Use:

```text
width = 384
height = 384
steps = 12 to 15
CFG = 7.5
ControlNet weight = 1.0
Scheduler = DDIM
```

If memory is stable on AGX Xavier, try `512x512` later. For Xavier NX, stay with `384x384`.
