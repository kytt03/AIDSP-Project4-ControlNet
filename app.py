from __future__ import annotations

import argparse
import json
from datetime import datetime

import gradio as gr
from PIL import Image

from src.config import DEFAULT_NEGATIVE_PROMPT, ModelConfig, OUTPUT_DIR
from src.pipeline import ControlNetGenerator, SCHEDULERS, save_image
from src.preprocess import canny_image, sketch_to_control


def build_generator(args: argparse.Namespace) -> ControlNetGenerator:
    config = ModelConfig(
        base_model=args.base_model,
        controlnet_model=args.controlnet_model,
        lora_path=args.lora_path,
        device=args.device,
        dtype=args.dtype,
        enable_cpu_offload=args.cpu_offload,
        enable_xformers=args.xformers,
        width=args.width,
        height=args.height,
    )
    return ControlNetGenerator(config)


def create_demo(generator: ControlNetGenerator) -> gr.Blocks:
    def capture_xavier_camera(camera_index: int):
        try:
            import cv2
        except Exception as exc:
            raise gr.Error(f"Server camera requires OpenCV inside the Xavier container: {exc}")

        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            raise gr.Error(
                f"Cannot open Xavier camera index {int(camera_index)}. "
                "Check /dev/video0 and Docker device mapping."
            )
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise gr.Error("Xavier camera opened but did not return a frame.")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame)

    def run(
        input_image: Image.Image,
        mode: str,
        prompt: str,
        negative_prompt: str,
        low_threshold: int,
        high_threshold: int,
        steps: int,
        cfg_scale: float,
        controlnet_weight: float,
        scheduler: str,
        seed: int,
    ):
        if input_image is None:
            raise gr.Error("Please upload an image or sketch first.")
        if not prompt.strip():
            raise gr.Error("Please enter a prompt.")

        if mode == "Canny Edge":
            control = canny_image(
                input_image,
                low_threshold,
                high_threshold,
                generator.config.width,
                generator.config.height,
            )
        else:
            control = sketch_to_control(
                input_image,
                generator.config.width,
                generator.config.height,
            )

        image, meta = generator.generate(
            control_image=control,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg_scale=cfg_scale,
            controlnet_weight=controlnet_weight,
            scheduler=scheduler,
            seed=seed,
        )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_image(control, f"{stamp}_control.png")
        save_image(image, f"{stamp}_generated.png")
        meta_path = OUTPUT_DIR / f"{stamp}_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary = (
            f"Latency: {meta['latency_sec']} sec\n"
            f"Scheduler: {scheduler}\n"
            f"Steps: {steps}, CFG: {cfg_scale}, ControlNet weight: {controlnet_weight}\n"
            f"Seed: {seed}\n"
            f"Saved: {meta_path}"
        )
        return control, image, summary

    with gr.Blocks(title="ControlNet Diffusion Studio") as demo:
        gr.Markdown("# ControlNet Diffusion Studio")
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    type="pil",
                    label="Input image or sketch",
                    sources=["upload", "webcam", "clipboard"],
                )
                with gr.Row():
                    camera_index = gr.Number(value=0, precision=0, label="Xavier camera index")
                    capture_button = gr.Button("Capture Xavier Camera")
                mode = gr.Radio(["Canny Edge", "Sketch"], value="Canny Edge", label="Control mode")
                prompt = gr.Textbox(
                    label="Prompt",
                    value="a futuristic sports car, cyberpunk city, high detail",
                    lines=2,
                )
                negative_prompt = gr.Textbox(
                    label="Negative prompt",
                    value=DEFAULT_NEGATIVE_PROMPT,
                    lines=2,
                )
                with gr.Row():
                    low_threshold = gr.Slider(1, 255, value=100, step=1, label="Canny low")
                    high_threshold = gr.Slider(1, 255, value=200, step=1, label="Canny high")
                with gr.Row():
                    steps = gr.Slider(5, 50, value=20, step=1, label="Steps")
                    cfg_scale = gr.Slider(1, 15, value=7.5, step=0.5, label="CFG")
                with gr.Row():
                    controlnet_weight = gr.Slider(0, 2, value=1.0, step=0.1, label="Control weight")
                    scheduler = gr.Dropdown(list(SCHEDULERS), value="DDIM", label="Scheduler")
                seed = gr.Number(value=42, precision=0, label="Seed")
                run_button = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                control_output = gr.Image(label="Control image")
                generated_output = gr.Image(label="Generated image")
                metadata = gr.Textbox(label="Run metadata", lines=6)

        capture_button.click(
            capture_xavier_camera,
            inputs=[camera_index],
            outputs=[input_image],
        )
        run_button.click(
            run,
            inputs=[
                input_image,
                mode,
                prompt,
                negative_prompt,
                low_threshold,
                high_threshold,
                steps,
                cfg_scale,
                controlnet_weight,
                scheduler,
                seed,
            ],
            outputs=[control_output, generated_output, metadata],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project 4 ControlNet demo")
    parser.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--controlnet-model", default="lllyasviel/sd-controlnet-canny")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--xformers", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generator = build_generator(args)
    create_demo(generator).launch(server_name=args.host, server_port=args.port)
