# Automated UI Asset Generator

CS BSc Thesis Project — University of Debrecen, Faculty of Informatics  
**Title:** Building a Web-Based Generative AI Tool for Automated UI Asset Creation using Open-Source Diffusion Models

## About
This is a local web application for generating UI graphical assets (icons, badges, and web illustrations) using open-source diffusion models from Hugging Face (`diffusers`), without relying on paid external APIs.

Currently implemented features:
- **Local diffusion inference** with FastAPI + PyTorch (`bfloat16` on CUDA)
- **Model switching** between:
  - `stabilityai/stable-diffusion-xl-base-1.0` (1024×1024, `DPM++ 2M Karras`) — main model
  - `stabilityai/sdxl-turbo` (4-step fast draft)
  - `stable-diffusion-v1-5/stable-diffusion-v1-5` (512×512) — kept as a baseline for comparison
- **UI style presets** (`flat_icon`, `3d_icon`, `line_icon`, `illustration`, `badge_logo`) with tailored positive and negative prompts
- **Post-processing** for UI use:
  - Automatic background removal and centering (`rembg` / `u2net`) for transparent PNGs
  - Raster-to-vector tracing (`vtracer`) for `.svg` export
- **Benchmark logging**: each run records generation time, post-processing time, peak GPU VRAM, and parameters to `benchmarks/generation_log.csv`

## Sample Output
Example generated locally with SDXL 1.0 (`prompt="rocket ship"`, `style="flat_icon"`, `steps=25`, `seed=42`, transparent PNG):

![Sample Rocket Icon](samples/rocket_flat_icon.png)

## Project Structure
```text
ui-asset-generator/
├── app/
│   ├── presets.py       # model configs and UI style prompt templates
│   ├── pipeline.py      # diffusers pipeline loading, VRAM cleanup, and timing
│   ├── postprocess.py   # background removal (rembg) and SVG export (vtracer)
│   └── benchmarks.py    # CSV logging for evaluation
├── benchmarks/
│   └── generation_log.csv
├── samples/
│   └── rocket_flat_icon.png
├── main.py              # FastAPI backend
├── index.html           # web interface
└── requirements.txt
```

## Setup & Run
Tested on Windows 11 with Python 3.12 and an NVIDIA RTX 5070 Ti Laptop GPU (12 GB VRAM).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

# PyTorch with CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Project dependencies
pip install -r requirements.txt

# Start the server
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser. The first run downloads the Hugging Face model weights and the `u2net` model to the local cache.

## Next Steps (Jan–Feb 2027)
- Systematic benchmarking across models, step counts, and styles
- Evaluating prompt adherence and resource usage for the thesis documentation
