from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import torch
from diffusers import (
    ControlNetModel,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    PNDMScheduler,
    StableDiffusionControlNetPipeline,
)
from PIL import Image

from .config import DEFAULT_NEGATIVE_PROMPT, ModelConfig, OUTPUT_DIR


SCHEDULERS = {
    "DDIM": DDIMScheduler,
    "Euler": EulerDiscreteScheduler,
    "Euler A": EulerAncestralDiscreteScheduler,
    "DPM-Solver": DPMSolverMultistepScheduler,
    "PNDM": PNDMScheduler,
}


def torch_dtype(name: str) -> torch.dtype:
    return torch.float16 if name == "float16" else torch.float32


class ControlNetGenerator:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.pipe = self._load_pipeline(config)

    def _load_pipeline(self, config: ModelConfig) -> StableDiffusionControlNetPipeline:
        dtype = torch_dtype(config.dtype)
        controlnet = ControlNetModel.from_pretrained(
            config.controlnet_model,
            torch_dtype=dtype,
        )
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            config.base_model,
            controlnet=controlnet,
            safety_checker=None,
            torch_dtype=dtype,
        )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        if config.lora_path:
            pipe.load_lora_weights(config.lora_path)

        if config.enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception as exc:
                print(f"xFormers unavailable, continuing without it: {exc}")

        if config.enable_cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(config.device)

        pipe.enable_attention_slicing()
        return pipe

    def set_scheduler(self, scheduler_name: str) -> None:
        scheduler_cls = SCHEDULERS.get(scheduler_name, DDIMScheduler)
        self.pipe.scheduler = scheduler_cls.from_config(self.pipe.scheduler.config)

    def generate(
        self,
        control_image: Image.Image,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        steps: int = 20,
        cfg_scale: float = 7.5,
        controlnet_weight: float = 1.0,
        scheduler: str = "DDIM",
        seed: int = 42,
    ) -> Tuple[Image.Image, Dict]:
        self.set_scheduler(scheduler)
        generator = torch.Generator(device=self.config.device)
        generator = generator.manual_seed(int(seed))

        start = time.perf_counter()
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=control_image,
            num_inference_steps=int(steps),
            guidance_scale=float(cfg_scale),
            controlnet_conditioning_scale=float(controlnet_weight),
            generator=generator,
            width=self.config.width,
            height=self.config.height,
        ).images[0]
        latency = time.perf_counter() - start

        meta = {
            **asdict(self.config),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": int(steps),
            "cfg_scale": float(cfg_scale),
            "controlnet_weight": float(controlnet_weight),
            "scheduler": scheduler,
            "seed": int(seed),
            "latency_sec": round(latency, 3),
        }
        return result, meta


def save_image(image: Image.Image, name: str, output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    image.save(path)
    return path
