"""Fast perception helpers: Rust (gga_fast) when available, pure-Python fallback."""
from __future__ import annotations

try:
    import gga_fast  # type: ignore
    _RUST = True
except Exception:  # pragma: no cover
    gga_fast = None
    _RUST = False


def frame_hash(jpeg: bytes) -> int:
    if _RUST:
        return int(gga_fast.frame_hash(jpeg))
    # fallback: built-in hash (not stable across runs but fine for change detection)
    return hash(jpeg)


def scene_grid(jpeg: bytes, grid_w: int = 8, grid_h: int = 8):
    if _RUST:
        return gga_fast.scene_grid(jpeg, grid_w, grid_h)
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    out = [0.0] * (grid_w * grid_h * 3)
    counts = [0] * (grid_w * grid_h)
    px = img.load()
    for y in range(h):
        gy = y * grid_h // h
        for x in range(w):
            gx = x * grid_w // w
            idx = gy * grid_w + gx
            r, g, b = px[x, y]
            out[idx * 3] += r
            out[idx * 3 + 1] += g
            out[idx * 3 + 2] += b
            counts[idx] += 1
    for i in range(grid_w * grid_h):
        c = max(1, counts[i])
        out[i * 3] /= c
        out[i * 3 + 1] /= c
        out[i * 3 + 2] /= c
    return out


def frame_diff(a: bytes, b: bytes, threshold: int = 8) -> float:
    if _RUST:
        return float(gga_fast.frame_diff(a, b, threshold))
    # fallback: simple byte length comparison
    return 1.0 if a != b else 0.0

def color_histogram(jpeg: bytes):
    if _RUST:
        return gga_fast.color_histogram(jpeg)
    return None

def motion_centers(a: bytes, b: bytes, threshold: int = 8, grid: int = 16):
    if _RUST:
        return gga_fast.motion_centers(a, b, threshold, grid)
    return []

def has_rust() -> bool:
    return _RUST