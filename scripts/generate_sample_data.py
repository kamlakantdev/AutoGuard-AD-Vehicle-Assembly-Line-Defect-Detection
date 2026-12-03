"""Generate realistic MVTec AD-structured vehicle assembly line images using Pillow/NumPy.

Creates `cable` (wiring harness cross-sections), `screw` (machined steel bolts),
and `metal_nut` (stamped hex flange nuts) in exact MVTec AD layout:
    data/mvtec_ad/<category>/
        train/good/*.png
        test/good/*.png
        test/<defect_type>/*.png
        ground_truth/<defect_type>/*_mask.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vehicle_defect_ad.data import summarize_category


def _add_industrial_lighting_and_noise(
    img_rgb: np.ndarray, rng: np.random.Generator, size: int
) -> np.ndarray:
    """Apply subtle factory ring-light shading and camera sensor noise."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size * (0.5 + rng.uniform(-0.04, 0.04))
    cy = size * (0.5 + rng.uniform(-0.04, 0.04))
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size * 0.75)
    vignette = np.clip(1.06 - 0.22 * (dist**2), 0.72, 1.10)
    gain = rng.uniform(0.95, 1.05)

    out = img_rgb.astype(np.float32) * vignette[..., None] * gain
    noise = rng.normal(0.0, 2.5, size=img_rgb.shape).astype(np.float32)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def _rotate_image_and_mask(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    angle: float,
    bg_color: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    pil_img = Image.fromarray(img_rgb).rotate(
        angle, resample=Image.Resampling.BILINEAR, fillcolor=bg_color
    )
    pil_mask = Image.fromarray(mask).rotate(
        angle, resample=Image.Resampling.NEAREST, fillcolor=0
    )
    return np.asarray(pil_img, dtype=np.uint8), np.asarray(pil_mask, dtype=np.uint8)


def _draw_circle(
    draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, fill: Any, outline: Any = None, width: int = 1
) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=width)


def _render_cable(
    rng: np.random.Generator, defect_type: str = "good", size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Render an automotive multi-core wiring harness cross-section (RGB)."""
    bg_val = int(rng.integers(195, 215))
    arr = np.full((size, size, 3), bg_val, dtype=np.uint8)
    streak = rng.normal(0, 4, size=(1, size, 1)).astype(np.float32)
    arr = np.clip(arr.astype(np.float32) + streak, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr)
    pil_mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(pil_img)
    mdraw = ImageDraw.Draw(pil_mask)

    cx = size // 2 + int(rng.integers(-5, 6))
    cy = size // 2 + int(rng.integers(-5, 6))
    outer_r = int(size * 0.34)
    inner_r = int(size * 0.25)

    # Outer black rubber sheath + inner filler
    _draw_circle(draw, cx, cy, outer_r, fill=(38, 34, 32))
    _draw_circle(draw, cx, cy, outer_r - 3, fill=None, outline=(54, 48, 46), width=3)
    _draw_circle(draw, cx, cy, inner_r, fill=(174, 168, 165))

    # Red, Blue, Yellow inner insulated wires (RGB)
    offsets = [
        (0, -int(size * 0.115)),
        (-int(size * 0.10), int(size * 0.085)),
        (int(size * 0.10), int(size * 0.085)),
    ]
    colors = [
        (205, 48, 42),   # Red wire
        (35, 90, 195),   # Blue wire
        (215, 190, 38),  # Yellow wire
    ]
    if defect_type == "cable_swap":
        colors[0], colors[1] = colors[1], colors[0]

    wire_r = int(size * 0.095)
    copper_r = int(size * 0.048)

    for idx, ((dx, dy), col) in enumerate(zip(offsets, colors)):
        wx, wy = cx + dx, cy + dy
        if defect_type == "missing_wire" and idx == 1:
            _draw_circle(draw, wx, wy, wire_r, fill=(28, 30, 32))
            _draw_circle(mdraw, wx, wy, wire_r, fill=255)
            continue

        _draw_circle(draw, wx, wy, wire_r, fill=col, outline=(25, 25, 25), width=2)
        _draw_circle(draw, wx, wy, copper_r, fill=(212, 138, 88))
        for s_ang in range(0, 360, 60):
            sx = wx + int(copper_r * 0.45 * np.cos(np.deg2rad(s_ang)))
            sy = wy + int(copper_r * 0.45 * np.sin(np.deg2rad(s_ang)))
            _draw_circle(draw, sx, sy, max(2, copper_r // 4), fill=(172, 102, 62))

        if defect_type == "cable_swap" and idx in (0, 1):
            _draw_circle(mdraw, wx, wy, wire_r, fill=255)

    if defect_type == "cut_outer_insulation":
        ang = rng.uniform(0, 2 * np.pi)
        px = cx + int((outer_r - 6) * np.cos(ang))
        py = cy + int((outer_r - 6) * np.sin(ang))
        p2x = cx + int((outer_r + 8) * np.cos(ang + 0.15))
        p2y = cy + int((outer_r + 8) * np.sin(ang + 0.15))
        draw.line((px, py, p2x, p2y), fill=(212, 208, 205), width=max(6, int(size * 0.055)))
        mdraw.line((px, py, p2x, p2y), fill=255, width=max(8, int(size * 0.065)))

    elif defect_type == "bent_wire":
        wx, wy = cx + offsets[0][0], cy + offsets[0][1]
        pts = [
            (wx, wy),
            (wx + int(size * 0.12), wy - int(size * 0.14)),
            (wx + int(size * 0.24), wy - int(size * 0.06)),
        ]
        draw.line(pts, fill=(212, 138, 88), width=max(5, int(size * 0.04)))
        mdraw.line(pts, fill=255, width=max(7, int(size * 0.055)))

    elif defect_type == "poke_insulation":
        wx, wy = cx + offsets[2][0], cy + offsets[2][1]
        px = wx + int(wire_r * 0.45)
        py = wy - int(wire_r * 0.2)
        pr = max(5, int(size * 0.035))
        _draw_circle(draw, px, py, pr, fill=(22, 22, 25))
        _draw_circle(mdraw, px, py, pr + 2, fill=255)

    angle = float(rng.uniform(-12.0, 12.0))
    img_rot, mask_rot = _rotate_image_and_mask(
        np.asarray(pil_img, dtype=np.uint8),
        np.asarray(pil_mask, dtype=np.uint8),
        angle,
        (bg_val, bg_val, bg_val),
    )
    img_out = _add_industrial_lighting_and_noise(img_rot, rng, size)
    return img_out, mask_rot


def _render_screw(
    rng: np.random.Generator, defect_type: str = "good", size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Render a machined steel automotive screw with helical threads (RGB)."""
    bg_val = int(rng.integers(212, 228))
    img = np.full((size, size, 3), bg_val, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)

    cx = size // 2
    head_w, head_h = int(size * 0.24), int(size * 0.11)
    head_top = int(size * 0.14)
    neck_w = int(size * 0.11)
    neck_top = head_top + head_h
    shank_top = neck_top + int(size * 0.09)
    shank_bot = int(size * 0.84)
    shank_half_w = int(size * 0.068)

    # Bolt head metallic horizontal gradient
    xs_h = np.arange(cx - head_w // 2, cx + head_w // 2)
    rel_h = np.abs(xs_h - cx) / max(1.0, head_w / 2.0)
    shades_h = np.clip(165 - 65 * (rel_h**1.5), 40, 220).astype(np.uint8)
    for c_i, ch_off in enumerate((4, 2, 0)):
        img[head_top : head_top + head_h, xs_h, c_i] = np.clip(shades_h + ch_off, 0, 255)

    # Threaded shank
    pitch = max(8, size // 24)
    for y in range(shank_top, shank_bot):
        phase = ((y - shank_top) % pitch) / float(pitch)
        tooth = int(np.sin(phase * 2.0 * np.pi) * (size * 0.018))
        x_l = cx - shank_half_w - max(0, tooth)
        x_r = cx + shank_half_w + max(0, tooth)
        xs = np.arange(x_l, x_r)
        rel = np.abs(xs - cx) / max(1.0, shank_half_w + 4)
        ridge = 18.0 * np.sin((y + 0.35 * (xs - cx)) * 2.0 * np.pi / pitch)
        vals = np.clip(142 - 52 * (rel**1.6) + ridge, 40, 210).astype(np.uint8)
        img[y, x_l:x_r, 0] = vals + 3
        img[y, x_l:x_r, 1] = vals + 1
        img[y, x_l:x_r, 2] = vals

    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw = ImageDraw.Draw(pil_img)
    mdraw = ImageDraw.Draw(pil_mask)

    # Outline head + slot + neck + tip
    draw.rectangle(
        (cx - head_w // 2, head_top, cx + head_w // 2, head_top + head_h),
        outline=(82, 78, 75),
        width=2,
    )
    draw.rectangle(
        (cx - int(size * 0.03), head_top, cx + int(size * 0.03), head_top + int(head_h * 0.55)),
        fill=(62, 58, 55),
    )
    draw.rectangle(
        (cx - neck_w // 2, neck_top, cx + neck_w // 2, shank_top),
        fill=(140, 136, 132),
    )
    tip_pts = [
        (cx - shank_half_w, shank_bot),
        (cx + shank_half_w, shank_bot),
        (cx + int(shank_half_w * 0.55), shank_bot + int(size * 0.04)),
        (cx - int(shank_half_w * 0.55), shank_bot + int(size * 0.04)),
    ]
    draw.polygon(tip_pts, fill=(124, 118, 115))

    if defect_type == "scratch_head":
        p1 = (cx - head_w // 3, head_top + 4)
        p2 = (cx + head_w // 3, head_top + head_h - 4)
        draw.line((p1, p2), fill=(242, 238, 235), width=max(3, size // 52))
        draw.line(
            ((p1[0], p1[1] + 2), (p2[0], p2[1] + 2)),
            fill=(48, 45, 45),
            width=max(2, size // 64),
        )
        mdraw.line((p1, p2), fill=255, width=max(7, size // 32))

    elif defect_type == "scratch_neck":
        p1 = (cx - neck_w // 2, neck_top + 3)
        p2 = (cx + neck_w // 2, shank_top - 2)
        draw.line((p1, p2), fill=(46, 42, 40), width=max(4, size // 44))
        mdraw.line((p1, p2), fill=255, width=max(8, size // 28))

    elif defect_type == "thread_side":
        gy = (shank_top + shank_bot) // 2 + int(rng.integers(-15, 16))
        gx = cx + shank_half_w + 1
        r = max(8, int(size * 0.045))
        _draw_circle(draw, gx, gy, r, fill=(bg_val, bg_val, bg_val))
        _draw_circle(draw, gx - 3, gy, max(4, r // 2), fill=(56, 52, 50))
        _draw_circle(mdraw, gx, gy, r + 3, fill=255)

    elif defect_type == "thread_top":
        ty = shank_top + int(size * 0.06)
        draw.rectangle(
            (cx - shank_half_w - 4, ty - 6, cx + shank_half_w + 4, ty + 8),
            fill=(65, 62, 60),
        )
        mdraw.rectangle(
            (cx - shank_half_w - 5, ty - 8, cx + shank_half_w + 5, ty + 10),
            fill=255,
        )

    elif defect_type == "manipulated_front":
        ty = shank_bot + int(size * 0.02)
        rx, ry = int(size * 0.065), int(size * 0.032)
        draw.ellipse((cx - rx + 6, ty - ry, cx + rx + 6, ty + ry), fill=(55, 50, 48))
        mdraw.ellipse((cx - rx - 2 + 6, ty - ry - 2, cx + rx + 8, ty + ry + 2), fill=255)

    angle = float(rng.uniform(-18.0, 18.0))
    img_rot, mask_rot = _rotate_image_and_mask(
        np.asarray(pil_img, dtype=np.uint8),
        np.asarray(pil_mask, dtype=np.uint8),
        angle,
        (bg_val, bg_val, bg_val),
    )
    return _add_industrial_lighting_and_noise(img_rot, rng, size), mask_rot


def _render_metal_nut(
    rng: np.random.Generator, defect_type: str = "good", size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Render a stamped hexagonal steel automotive flange nut (RGB)."""
    bg_val = int(rng.integers(58, 72))
    pil_img = Image.new("RGB", (size, size), (bg_val, bg_val, bg_val))
    pil_mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(pil_img)
    mdraw = ImageDraw.Draw(pil_mask)

    cx = size // 2 + int(rng.integers(-4, 5))
    cy = size // 2 + int(rng.integers(-4, 5))
    outer_r = int(size * 0.35)
    bore_r = int(size * 0.14)

    base_angle = float(rng.uniform(-15.0, 15.0))
    pts = []
    for k in range(6):
        ang = np.deg2rad(60 * k + base_angle)
        rad = int(outer_r * 0.72) if (defect_type == "bent" and k == 1) else outer_r
        pts.append((cx + int(rad * np.cos(ang)), cy + int(rad * np.sin(ang))))

    draw.polygon(pts, fill=(188, 182, 178), outline=(122, 116, 112), width=3)

    if defect_type != "flip":
        _draw_circle(draw, cx, cy, int(outer_r * 0.68), fill=None, outline=(160, 154, 150), width=2)
    else:
        _draw_circle(draw, cx, cy, int(outer_r * 0.78), fill=None, outline=(102, 98, 95), width=6)
        _draw_circle(mdraw, cx, cy, int(outer_r * 0.78), fill=None, outline=255, width=8)

    _draw_circle(draw, cx, cy, bore_r + 5, fill=(124, 118, 115))
    _draw_circle(draw, cx, cy, bore_r, fill=(bg_val, bg_val, bg_val))

    if defect_type == "bent":
        _draw_circle(mdraw, pts[1][0], pts[1][1], int(size * 0.085), fill=255)
    elif defect_type == "color":
        sx, sy = cx - int(size * 0.15), cy - int(size * 0.12)
        rx, ry = int(size * 0.085), int(size * 0.055)
        draw.ellipse((sx - rx, sy - ry, sx + rx, sy + ry), fill=(158, 72, 34))
        mdraw.ellipse((sx - rx - 2, sy - ry - 2, sx + rx + 2, sy + ry + 2), fill=255)
    elif defect_type == "scratch":
        p1 = (cx - int(size * 0.22), cy + int(size * 0.10))
        p2 = (cx + int(size * 0.18), cy + int(size * 0.20))
        draw.line((p1, p2), fill=(48, 44, 42), width=max(4, size // 48))
        mdraw.line((p1, p2), fill=255, width=max(8, size // 28))

    img_out = _add_industrial_lighting_and_noise(
        np.asarray(pil_img, dtype=np.uint8), rng, size
    )
    return img_out, np.asarray(pil_mask, dtype=np.uint8)


CATEGORY_SPECS = {
    "cable": {
        "renderer": _render_cable,
        "defects": [
            "bent_wire",
            "cable_swap",
            "cut_outer_insulation",
            "missing_wire",
            "poke_insulation",
        ],
    },
    "screw": {
        "renderer": _render_screw,
        "defects": [
            "manipulated_front",
            "scratch_head",
            "scratch_neck",
            "thread_side",
            "thread_top",
        ],
    },
    "metal_nut": {
        "renderer": _render_metal_nut,
        "defects": ["bent", "color", "flip", "scratch"],
    },
}


def generate_dataset(
    output_dir: Path,
    categories: list[str],
    n_train_good: int = 36,
    n_test_good: int = 12,
    n_test_per_defect: int = 6,
    image_size: int = 256,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    for cat in categories:
        if cat not in CATEGORY_SPECS:
            raise ValueError(
                f"Unsupported synthetic category '{cat}'. Choose from {list(CATEGORY_SPECS)}"
            )
        spec = CATEGORY_SPECS[cat]
        renderer = spec["renderer"]
        cat_dir = output_dir / cat

        train_good_dir = cat_dir / "train" / "good"
        test_good_dir = cat_dir / "test" / "good"
        train_good_dir.mkdir(parents=True, exist_ok=True)
        test_good_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n_train_good):
            img, _ = renderer(rng, defect_type="good", size=image_size)
            Image.fromarray(img).save(train_good_dir / f"{i:03d}.png")

        for i in range(n_test_good):
            img, _ = renderer(rng, defect_type="good", size=image_size)
            Image.fromarray(img).save(test_good_dir / f"{i:03d}.png")

        for defect in spec["defects"]:
            defect_dir = cat_dir / "test" / defect
            gt_dir = cat_dir / "ground_truth" / defect
            defect_dir.mkdir(parents=True, exist_ok=True)
            gt_dir.mkdir(parents=True, exist_ok=True)

            for i in range(n_test_per_defect):
                img, mask = renderer(rng, defect_type=defect, size=image_size)
                Image.fromarray(img).save(defect_dir / f"{i:03d}.png")
                Image.fromarray(mask).save(gt_dir / f"{i:03d}_mask.png")

        summary = summarize_category(output_dir, cat)
        print(
            f"Generated {cat:10s} | train_good={summary['train_good']} | "
            f"test_good={summary['test_good']} | test_defect={summary['test_defect']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate MVTec AD-formatted industrial vehicle assembly line dataset."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["cable", "screw", "metal_nut"])
    parser.add_argument("--train-good", type=int, default=36)
    parser.add_argument("--test-good", type=int, default=12)
    parser.add_argument("--test-per-defect", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        output_dir=args.output_dir,
        categories=args.categories,
        n_train_good=args.train_good,
        n_test_good=args.test_good,
        n_test_per_defect=args.test_per_defect,
        image_size=args.image_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
