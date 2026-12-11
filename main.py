"""FastAPI server for the Automated UI Asset Generator thesis project."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from app.benchmarks import BENCHMARK_CSV, log_generation, read_benchmarks
from app.pipeline import AssetPipelineManager
from app.postprocess import image_to_data_url, remove_background, vectorize_to_svg
from app.presets import DEFAULT_MODEL_ID, MODELS, STYLE_PRESETS, build_prompt, serialize_config

ROOT_DIR = Path(__file__).resolve().parent
INDEX_FILE = ROOT_DIR / "index.html"

pipeline_manager = AssetPipelineManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load the default model on startup so the first user request is fast.
    # Comment this out if you prefer lazy loading on first request.
    await asyncio.to_thread(pipeline_manager.warmup, DEFAULT_MODEL_ID)
    yield
    pipeline_manager.shutdown()


app = FastAPI(
    title="Automated UI Asset Generator",
    description="Open-source diffusion pipeline for generating transparent PNG and vector SVG UI assets.",
    version="2.0.0",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    style: str = Field(default="flat_icon")
    model: str = Field(default=DEFAULT_MODEL_ID)
    steps: Optional[int] = Field(default=None, ge=1, le=60)
    guidance_scale: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    size: Optional[int] = Field(default=None, ge=256, le=1024)
    remove_bg: bool = Field(default=True)
    vectorize_svg: bool = Field(default=True)


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return INDEX_FILE.read_text(encoding="utf-8")


@app.get("/api/config")
async def get_config():
    return {
        **serialize_config(),
        "hardware": pipeline_manager.get_hardware_info(),
    }


@app.get("/api/benchmarks")
async def get_benchmarks(limit: int = 50):
    return read_benchmarks(limit=limit)


@app.get("/api/benchmarks/csv")
async def download_benchmarks_csv():
    if not BENCHMARK_CSV.exists():
        raise HTTPException(status_code=404, detail="No benchmark data recorded yet.")
    return FileResponse(
        path=BENCHMARK_CSV,
        media_type="text/csv",
        filename="generation_log.csv",
    )


def _run_full_pipeline(req: GenerateRequest) -> dict:
    if req.model not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")
    if req.style not in STYLE_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown style: {req.style}")

    full_prompt, negative_prompt = build_prompt(req.prompt, req.style)
    cfg = MODELS[req.model]
    eff_steps = req.steps if req.steps is not None else cfg.default_steps
    eff_guidance = req.guidance_scale if req.guidance_scale is not None else cfg.default_guidance
    eff_size = req.size if req.size is not None else cfg.default_size

    gen = pipeline_manager.generate(
        prompt=full_prompt,
        negative_prompt=negative_prompt,
        model_id=req.model,
        steps=eff_steps,
        guidance_scale=eff_guidance,
        seed=req.seed,
        width=eff_size,
        height=eff_size,
    )

    post_start = time.perf_counter()
    raw_image = gen.image
    final_image = remove_background(raw_image, center=True) if req.remove_bg else raw_image

    svg_code: Optional[str] = None
    if req.vectorize_svg:
        svg_code = vectorize_to_svg(final_image, style_id=req.style)

    post_time = round(time.perf_counter() - post_start, 3)
    total_time = round(gen.generation_time_s + post_time, 3)

    log_generation(
        {
            "model_id": gen.model_id,
            "model_repo": gen.model_repo,
            "style_id": req.style,
            "prompt": req.prompt.strip(),
            "width": gen.width,
            "height": gen.height,
            "steps": eff_steps,
            "guidance_scale": eff_guidance,
            "seed": gen.seed,
            "remove_bg": req.remove_bg,
            "vectorize_svg": req.vectorize_svg,
            "generation_time_s": gen.generation_time_s,
            "postprocess_time_s": post_time,
            "total_time_s": total_time,
            "peak_vram_mb": gen.peak_vram_mb,
        }
    )

    return {
        "image": image_to_data_url(final_image),
        "raw_image": image_to_data_url(raw_image) if req.remove_bg else None,
        "svg": svg_code,
        "full_prompt": full_prompt,
        "negative_prompt": negative_prompt if cfg.supports_negative_prompt else "",
        "metrics": {
            "model_id": gen.model_id,
            "model_label": cfg.label,
            "style_id": req.style,
            "width": gen.width,
            "height": gen.height,
            "steps": eff_steps,
            "guidance_scale": eff_guidance,
            "seed": gen.seed,
            "generation_time_s": gen.generation_time_s,
            "postprocess_time_s": post_time,
            "total_time_s": total_time,
            "peak_vram_mb": gen.peak_vram_mb,
        },
    }


@app.post("/api/generate")
@app.post("/generate")
async def generate_asset(req: GenerateRequest):
    return await asyncio.to_thread(_run_full_pipeline, req)
