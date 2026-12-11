"""Model registry and UI-focused prompt/style presets."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ModelConfig:
    id: str
    label: str
    repo_id: str
    description: str
    default_steps: int
    default_guidance: float
    default_size: int
    use_karras: bool
    use_fp16_variant: bool
    supports_negative_prompt: bool


@dataclass(frozen=True)
class StylePreset:
    id: str
    label: str
    description: str
    prompt_prefix: str
    prompt_suffix: str
    negative_prompt: str
    default_remove_bg: bool
    recommended_svg: bool


MODELS: dict[str, ModelConfig] = {
    "sdxl_base": ModelConfig(
        id="sdxl_base",
        label="SDXL 1.0 (Recommended)",
        repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        description="High-quality 1024x1024 open-source diffusion model. Best geometry, clean edges, and prompt adherence.",
        default_steps=25,
        default_guidance=7.5,
        default_size=1024,
        use_karras=True,
        use_fp16_variant=True,
        supports_negative_prompt=True,
    ),
    "sdxl_turbo": ModelConfig(
        id="sdxl_turbo",
        label="SDXL-Turbo (Fast Draft)",
        repo_id="stabilityai/sdxl-turbo",
        description="Distilled SDXL model for rapid 4-step prototyping (~0.5s per image).",
        default_steps=4,
        default_guidance=0.0,
        default_size=512,
        use_karras=False,
        use_fp16_variant=True,
        supports_negative_prompt=False,
    ),
    "sd15_baseline": ModelConfig(
        id="sd15_baseline",
        label="SD 1.5 (Baseline)",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        description="Lightweight 512x512 baseline model for thesis comparison against SDXL.",
        default_steps=25,
        default_guidance=7.5,
        default_size=512,
        use_karras=True,
        use_fp16_variant=False,
        supports_negative_prompt=True,
    ),
}

DEFAULT_MODEL_ID = "sdxl_base"

BASE_NEGATIVE = (
    "text, letters, watermark, signature, website, UI layout, mockup, dashboard, "
    "card, frame, border, multiple objects, grid, collage, "
    "blurry, noisy, messy, low quality, deformed, complex background, shadow"
)

STYLE_PRESETS: dict[str, StylePreset] = {
    "flat_icon": StylePreset(
        id="flat_icon",
        label="Flat Vector Icon",
        description="Crisp minimalist vector icon with clean geometric shapes and bold flat colors.",
        prompt_prefix="a single centered minimalist flat vector icon of ",
        prompt_suffix=(
            ", clean geometric shapes, bold flat colors, crisp sharp edges, "
            "professional mobile app icon design, isolated on a pure solid white background, "
            "centered composition, ample white margin around subject"
        ),
        negative_prompt=f"{BASE_NEGATIVE}, photorealistic, 3d render, realistic photo, gradient background, grey background",
        default_remove_bg=True,
        recommended_svg=True,
    ),
    "3d_icon": StylePreset(
        id="3d_icon",
        label="3D App Icon",
        description="Smooth glossy 3D isometric icon with soft studio lighting.",
        prompt_prefix="a single centered 3D glossy clay icon of ",
        prompt_suffix=(
            ", smooth rounded 3D geometry, soft studio lighting, subtle reflections, "
            "vibrant modern colors, blender 3d render style, isolated on a pure solid white background, "
            "centered composition, ample white margin"
        ),
        negative_prompt=f"{BASE_NEGATIVE}, flat 2d, sketch, wireframe, dark background, grey background, realistic photo",
        default_remove_bg=True,
        recommended_svg=False,
    ),
    "line_icon": StylePreset(
        id="line_icon",
        label="Monoline Icon",
        description="Clean single-weight outline icon ideal for toolbars and navigation.",
        prompt_prefix="a single centered minimalist monoline outline icon of ",
        prompt_suffix=(
            ", uniform clean dark stroke weight, simple geometric vector line art, "
            "minimalist iconography, pure solid white background, centered, ample white margin"
        ),
        negative_prompt=f"{BASE_NEGATIVE}, shading, gradients, 3d, photorealistic, filled background, color gradients, sketch",
        default_remove_bg=True,
        recommended_svg=True,
    ),
    "illustration": StylePreset(
        id="illustration",
        label="Web Illustration",
        description="Modern flat editorial spot illustration for landing pages and empty states.",
        prompt_prefix="a clean modern flat vector spot illustration of ",
        prompt_suffix=(
            ", harmonious vibrant color palette, smooth geometric shapes, minimalist editorial illustration, "
            "isolated on a pure solid white background, centered composition"
        ),
        negative_prompt=f"{BASE_NEGATIVE}, photorealistic, 3d render, messy sketch, dark noisy background",
        default_remove_bg=True,
        recommended_svg=True,
    ),
    "badge_logo": StylePreset(
        id="badge_logo",
        label="App Badge / Emblem",
        description="Rounded-square app store icon or minimalist geometric emblem.",
        prompt_prefix="a single centered modern rounded-square app icon badge featuring ",
        prompt_suffix=(
            ", clean geometric symbol, modern product branding, crisp edges, vibrant accent color, "
            "isolated on a pure solid white background, centered composition"
        ),
        negative_prompt=f"{BASE_NEGATIVE}, photorealistic, cluttered details, realistic photo, grey background",
        default_remove_bg=True,
        recommended_svg=True,
    ),
}


def build_prompt(user_prompt: str, style_id: str) -> tuple[str, str]:
    """Return (full_prompt, negative_prompt) for a given user prompt and style."""
    clean_prompt = user_prompt.strip()
    preset = STYLE_PRESETS.get(style_id, STYLE_PRESETS["flat_icon"])
    full_prompt = f"{preset.prompt_prefix}{clean_prompt}{preset.prompt_suffix}"
    return full_prompt, preset.negative_prompt


def serialize_config() -> dict:
    """Return JSON-serializable model and style definitions for the frontend."""
    return {
        "default_model": DEFAULT_MODEL_ID,
        "models": [asdict(m) for m in MODELS.values()],
        "styles": [asdict(s) for s in STYLE_PRESETS.values()],
    }
