from dataclasses import dataclass
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class ModelConfig:
    base_model: str = "runwayml/stable-diffusion-v1-5"
    controlnet_model: str = "lllyasviel/sd-controlnet-canny"
    lora_path: Optional[str] = None
    device: str = "cuda"
    dtype: str = "float16"
    enable_cpu_offload: bool = False
    enable_xformers: bool = False
    width: int = 512
    height: int = 512


DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, extra limbs, bad anatomy, text, watermark"
)
