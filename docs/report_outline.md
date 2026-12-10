# Report Outline

## 1. Topic

ControlNet-guided diffusion image generation with Canny / sketch conditioning.

Key sentence:

> The system is not only text-to-image generation. It controls image generation using both text semantics and visual structure.

## 2. Motivation

Stable Diffusion can generate images from text, but text alone cannot precisely control layout, shape, and object position. ControlNet adds an extra visual condition such as Canny edge or sketch, making the generated image follow a user-provided structure.

## 3. System Pipeline

```text
Input image or sketch
  -> Canny / sketch preprocessing
  -> Control image
  -> Text prompt
  -> CLIP text encoder
  -> Stable Diffusion + ControlNet
  -> U-Net denoising with scheduler
  -> VAE decoder
  -> Generated image
```

## 4. AI Model Explanation

- CLIP text encoder converts prompt tokens into semantic embeddings.
- VAE decoder converts latent representation into RGB image.
- U-Net predicts noise at each denoising step.
- Scheduler controls the reverse diffusion trajectory.
- Cross-attention injects text information into U-Net.
- ControlNet injects the edge/sketch condition into the diffusion process.

## 5. Experiments

### Steps

Compare `10, 20, 30, 50`.

Expected discussion:

- Low steps: faster, less detail.
- Medium steps: good speed-quality tradeoff.
- High steps: better details but diminishing returns.

### CFG Scale

Compare `3, 7.5, 12`.

Expected discussion:

- Low CFG: more freedom, weaker prompt alignment.
- Medium CFG: balanced.
- High CFG: stronger prompt alignment, possible artifacts.

### ControlNet Weight

Compare `0.3, 0.7, 1.0, 1.5`.

Expected discussion:

- Low weight: weak structural control.
- Medium weight: balanced structure and style.
- High weight: strong structure, reduced creative freedom.

### Scheduler

Compare `DDIM`, `Euler`, `DPM-Solver`, and `PNDM`.

Expected discussion:

- Different schedulers trade speed, stability, and detail.

## 6. Evaluation Metrics

Use the generated `metrics.csv` for:

- Latency per generation
- Visual quality comparison
- Edge/control alignment by human observation
- Prompt alignment by human rating

Optional advanced metrics:

- CLIPScore for prompt-image similarity
- SSIM or edge overlap between generated edge map and control edge

## 7. Jetson Xavier Demo

Show:

- Web UI running on Jetson Xavier
- Canny edge control image
- Generated output
- Latency from metadata
- Parameter change effect

## 8. Team Work Split

Suggested roles:

- Model and inference pipeline
- Web demo and UI
- Experiments and metrics
- Jetson Xavier deployment
- Slides and presentation

## 9. Conclusion

ControlNet improves controllability in diffusion image generation by combining text prompt semantics with visual structure. The parameter analysis shows the tradeoff between speed, image quality, prompt alignment, and structural control.
