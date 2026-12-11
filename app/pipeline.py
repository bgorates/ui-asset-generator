"""Diffusion pipeline manager with clean VRAM switching and GPU telemetry."""

from dataclasses import dataclass
import gc
import threading
import time
from typing import Optional

from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler
from PIL import Image
import torch

from app.presets import DEFAULT_MODEL_ID, MODELS, ModelConfig


@dataclass
class GenerationResult:
    image: Image.Image
    model_id: str
    model_repo: str
    generation_time_s: float
    peak_vram_mb: float
    seed: int
    width: int
    height: int


class AssetPipelineManager:
    """Manages a single active Hugging Face diffusion pipeline in GPU VRAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe = None
        self._current_model_id: Optional[str] = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._device == "cuda":
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._dtype = torch.float32

    @property
    def current_model_id(self) -> Optional[str]:
        return self._current_model_id

    def get_hardware_info(self) -> dict:
        if self._device == "cuda":
            props = torch.cuda.get_device_properties(0)
            return {
                "device": "cuda",
                "gpu_name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "loaded_model": self._current_model_id,
            }
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "total_vram_gb": 0.0,
            "loaded_model": self._current_model_id,
        }

    def _unload_locked(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._current_model_id = None
            gc.collect()
            if self._device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def _load_locked(self, model_id: str) -> ModelConfig:
        if model_id not in MODELS:
            raise ValueError(f"Unknown model_id '{model_id}'. Available: {list(MODELS.keys())}")

        cfg = MODELS[model_id]
        if self._current_model_id == model_id and self._pipe is not None:
            return cfg

        self._unload_locked()

        load_kwargs = {"dtype": self._dtype}
        if cfg.use_fp16_variant and self._device == "cuda":
            load_kwargs["variant"] = "fp16"

        pipe = AutoPipelineForText2Image.from_pretrained(cfg.repo_id, **load_kwargs)

        if cfg.use_karras:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="dpmsolver++",
            )

        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()

        pipe = pipe.to(self._device)
        self._pipe = pipe
        self._current_model_id = model_id
        return cfg

    def warmup(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        """Pre-load the default model on server startup."""
        with self._lock:
            self._load_locked(model_id)

    def shutdown(self) -> None:
        """Free GPU memory cleanly on server shutdown."""
        with self._lock:
            self._unload_locked()

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        model_id: str = DEFAULT_MODEL_ID,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: int = 42,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> GenerationResult:
        """Run text-to-image inference and return the image with timing & VRAM stats."""
        with self._lock:
            cfg = self._load_locked(model_id)

            eff_steps = steps if steps is not None else cfg.default_steps
            eff_guidance = guidance_scale if guidance_scale is not None else cfg.default_guidance
            eff_width = width if width is not None else cfg.default_size
            eff_height = height if height is not None else cfg.default_size

            # Diffusion latent dimensions must be multiples of 8
            eff_width = max(256, (eff_width // 8) * 8)
            eff_height = max(256, (eff_height // 8) * 8)

            generator = torch.Generator(device=self._device).manual_seed(int(seed))

            if self._device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()

            start = time.perf_counter()

            call_kwargs = {
                "prompt": prompt,
                "num_inference_steps": int(eff_steps),
                "guidance_scale": float(eff_guidance),
                "width": eff_width,
                "height": eff_height,
                "generator": generator,
            }
            if cfg.supports_negative_prompt and negative_prompt:
                call_kwargs["negative_prompt"] = negative_prompt

            with torch.inference_mode():
                image = self._pipe(**call_kwargs).images[0]

            if self._device == "cuda":
                torch.cuda.synchronize()
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            else:
                peak_vram_mb = 0.0

            gen_time = round(time.perf_counter() - start, 3)

            return GenerationResult(
                image=image,
                model_id=cfg.id,
                model_repo=cfg.repo_id,
                generation_time_s=gen_time,
                peak_vram_mb=peak_vram_mb,
                seed=int(seed),
                width=eff_width,
                height=eff_height,
            )
