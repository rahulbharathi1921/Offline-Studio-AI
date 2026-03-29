from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ProgressCallback = Callable[[int, int, float, Optional[float]], None]


class ImageEngine:
    """Small img2img wrapper with conservative defaults for 4GB GPUs."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        use_cpu_offload: bool = False,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.local_files_only = local_files_only
        self.uses_cpu_offload = self.device == "cuda" and use_cpu_offload
        self.pipe: Optional[StableDiffusionImg2ImgPipeline] = None
        self.loaded_model_path: Optional[str] = None

        if model_id is not None:
            self.load_model(model_id)

    def load_model(self, model_path: str) -> None:
        resolved_path = str(Path(model_path).resolve())
        if self.loaded_model_path == resolved_path and self.pipe is not None:
            return

        if not Path(resolved_path).exists():
            raise FileNotFoundError(f"Local model path not found: {resolved_path}")

        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            if self.device == "cuda":
                torch.cuda.empty_cache()

        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            resolved_path,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=self.local_files_only,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

        if self.uses_cpu_offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe = self.pipe.to(self.device)

        if self.device == "cuda":
            self.pipe.enable_attention_slicing()
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        self.loaded_model_path = resolved_path

    @staticmethod
    def _prepare_image(image: Image.Image, target_size: int) -> Image.Image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        
        # Adaptive contrast and sharpness based on image characteristics
        # Less aggressive for portrait photos to preserve facial details
        contrast_factor = 1.02  # Reduced from 1.04 for better face preservation
        sharpness_factor = 1.05  # Reduced from 1.08 to avoid artifacts
        
        image = ImageEnhance.Contrast(image).enhance(contrast_factor)
        image = ImageEnhance.Sharpness(image).enhance(sharpness_factor)

        contained = ImageOps.contain(image, (target_size, target_size), Image.Resampling.LANCZOS)
        
        # Use neutral gray background instead of beige for better color balance
        canvas = Image.new("RGB", (target_size, target_size), color=(128, 128, 128))
        x_offset = (target_size - contained.width) // 2
        y_offset = (target_size - contained.height) // 2
        canvas.paste(contained, (x_offset, y_offset))
        return canvas

    @staticmethod
    def _enhance_output(image: Image.Image, detail_boost: float) -> Image.Image:
        enhanced = image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=140, threshold=3))
        if detail_boost != 1.0:
            enhanced = ImageEnhance.Sharpness(enhanced).enhance(detail_boost)
        return enhanced

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        model_path: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        strength: float = 0.55,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 20,
        seed: Optional[int] = None,
        target_size: int = 512,
        first_pass_size: Optional[int] = None,
        detail_boost: float = 1.1,
        refinement_steps: int = 0,
        refinement_strength: float = 0.2,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Image.Image:
        if model_path is not None:
            self.load_model(model_path)
        if self.pipe is None:
            raise RuntimeError("No local model has been loaded.")

        initial_size = first_pass_size or target_size
        prepared_image = self._prepare_image(image, initial_size)
        total_progress_steps = int(num_inference_steps) + int(max(refinement_steps, 0))
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.device == "cuda"
            else nullcontext()
        )
        start_time = time.time()

        def make_generator(seed_value: Optional[int]):
            if seed_value is None:
                return None
            return torch.Generator(device=self.device).manual_seed(int(seed_value))

        def emit_progress(step_index: int) -> None:
            if progress_callback is None:
                return
            safe_step = max(step_index, 0)
            elapsed = time.time() - start_time
            eta = None
            if safe_step > 0 and total_progress_steps > 0:
                eta = (elapsed / safe_step) * max(total_progress_steps - safe_step, 0)
            progress_callback(safe_step, total_progress_steps, elapsed, eta)

        def run_pass(
            source_image: Image.Image,
            *,
            pass_strength: float,
            pass_steps: int,
            generator_seed: Optional[int],
            progress_offset: int,
        ) -> Image.Image:
            generator = make_generator(generator_seed)

            def step_callback(_pipe, step_index, _timestep, callback_kwargs):
                emit_progress(progress_offset + step_index + 1)
                return callback_kwargs

            def legacy_callback(step_index, _timestep, _latents):
                emit_progress(progress_offset + step_index + 1)

            pipe_kwargs = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "image": source_image,
                "strength": pass_strength,
                "guidance_scale": guidance_scale,
                "num_inference_steps": pass_steps,
                "generator": generator,
            }

            with torch.inference_mode():
                with autocast_context:
                    try:
                        return self.pipe(
                            **pipe_kwargs,
                            callback_on_step_end=step_callback,
                            callback_on_step_end_tensor_inputs=[],
                        ).images[0]
                    except TypeError:
                        return self.pipe(
                            **pipe_kwargs,
                            callback=legacy_callback,
                            callback_steps=1,
                        ).images[0]

        result = run_pass(
            prepared_image,
            pass_strength=strength,
            pass_steps=int(num_inference_steps),
            generator_seed=seed,
            progress_offset=0,
        )

        if refinement_steps > 0 and target_size > initial_size:
            refined_input = result.resize((target_size, target_size), Image.Resampling.LANCZOS)
            result = run_pass(
                refined_input,
                pass_strength=refinement_strength,
                pass_steps=int(refinement_steps),
                generator_seed=None if seed is None else int(seed) + 9973,
                progress_offset=int(num_inference_steps),
            )

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return self._enhance_output(result, detail_boost)
