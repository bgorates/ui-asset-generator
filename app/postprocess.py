"""UI asset post-processing: background removal, centering, and SVG vectorization."""

import io
import threading
from typing import Optional

from PIL import Image
from rembg import new_session, remove
import vtracer

_rembg_lock = threading.Lock()
_rembg_session = None


def _get_rembg_session():
    global _rembg_session
    if _rembg_session is None:
        with _rembg_lock:
            if _rembg_session is None:
                _rembg_session = new_session("u2net")
    return _rembg_session


def center_on_square_canvas(image: Image.Image, padding_ratio: float = 0.08) -> Image.Image:
    """Trim transparent margins and center the foreground neatly on a square RGBA canvas."""
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        return rgba

    cropped = rgba.crop(bbox)
    cw, ch = cropped.size
    side = max(cw, ch)
    pad = max(8, int(side * padding_ratio))
    canvas_size = side + 2 * pad

    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    offset_x = (canvas_size - cw) // 2
    offset_y = (canvas_size - ch) // 2
    canvas.paste(cropped, (offset_x, offset_y), cropped)
    return canvas


def remove_background(image: Image.Image, center: bool = True) -> Image.Image:
    """Remove background using local rembg (u2net) and optionally center the icon."""
    session = _get_rembg_session()
    result = remove(image.convert("RGBA"), session=session)
    if center:
        result = center_on_square_canvas(result)
    return result


def vectorize_to_svg(image: Image.Image, style_id: str = "flat_icon") -> str:
    """Convert a raster UI asset into a clean scalable SVG string using vtracer."""
    if style_id == "line_icon":
        config = vtracer.Config.bw()
        config.filter_speckle = 6
    elif style_id == "3d_icon":
        config = vtracer.Config.photo()
        config.filter_speckle = 6
    else:
        config = vtracer.Config.poster()
        config.filter_speckle = 6
        config.color_precision = 6
        config.layer_difference = 16

    buf = io.BytesIO()
    image.convert("RGBA").save(buf, format="PNG")
    svg_str: str = config.convert_bytes(buf.getvalue(), format="png")
    return svg_str


def image_to_data_url(image: Image.Image) -> str:
    """Encode a PIL image to a base64 PNG data URL."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    import base64

    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"
