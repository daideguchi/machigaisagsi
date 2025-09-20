#!/usr/bin/env python3
"""make_bounce_spotdiff.py

Generate a spot-the-difference style video with two panels where images bounce like a DVD logo.
Left panel shows ``left_count`` sprites, right panel shows one fewer so viewers can search for the
missing image. All sizing and movement follows the "Randomized Boundary Bounce" rules from
``要件``. The script outputs an H.264/MP4 file that can be dropped into Canva.

Usage example
-------------
python make_bounce_spotdiff.py \
    --images ./images \
    --out ./bounce_spotdiff_90s.mp4 \
    --duration 90 \
    --fps 30 \
    --width 1920 --height 1080 \
    --left-count 6 --right-count 5 \
    --seed 42

Dependencies: pillow, moviepy, numpy (and an ffmpeg runtime in PATH).
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from moviepy import VideoClip

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def list_images(dir_path: str) -> List[str]:
    """Return sorted image paths with allowed extensions."""
    files: List[str] = []
    for name in sorted(os.listdir(dir_path)):
        ext = os.path.splitext(name)[1].lower()
        if ext in VALID_EXTS:
            files.append(os.path.join(dir_path, name))
    return files


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def reflect_1d(p0: float, v: float, t: float, lo: float, hi: float) -> float:
    """Analytic reflection (triangle wave) inside [lo, hi]."""
    length = hi - lo
    if length <= 0:
        return lo
    travel = (p0 - lo) + v * t
    period = 2 * length
    mod = travel % period
    if mod < 0:
        mod += period
    return lo + (mod if mod <= length else (2 * length - mod))


def compute_scale_for_target_area(img_w: int, img_h: int, target_area: float) -> float:
    """Return scale factor that moves the sprite area near target_area."""
    if img_w <= 0 or img_h <= 0:
        return 1.0
    if target_area <= 0:
        return 1.0
    area = img_w * img_h
    if area <= 0:
        return 1.0
    return math.sqrt(target_area / area)


def load_image_rgba(path: str) -> Image.Image:
    """Load image as RGBA while respecting EXIF orientation."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGBA")


@dataclass
class Sprite:
    img: Image.Image
    width: int
    height: int
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    x0: float
    y0: float
    vx: float
    vy: float

    def pos_at(self, t: float) -> Tuple[float, float]:
        x = reflect_1d(self.x0, self.vx, t, self.min_x, self.max_x)
        y = reflect_1d(self.y0, self.vy, t, self.min_y, self.max_y)
        return x, y


def compose_frame(
    t: float,
    width: int,
    height: int,
    left_sprites: Sequence[Sprite],
    right_sprites: Sequence[Sprite],
    *,
    pad: int,
    bg_color: Tuple[int, int, int] = (16, 20, 28),
    divider_color: Tuple[int, int, int] = (240, 240, 240),
    divider_width: int = 4,
    show_framebox: bool = False,
) -> np.ndarray:
    """Render a frame for time *t* as an RGB array."""
    canvas = Image.new("RGB", (width, height), bg_color)

    if show_framebox:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            [pad, pad, width // 2 - pad, height - pad],
            outline=(70, 90, 120),
            width=2,
        )
        draw.rectangle(
            [width // 2 + pad, pad, width - pad, height - pad],
            outline=(70, 90, 120),
            width=2,
        )

    for sprite in left_sprites:
        x, y = sprite.pos_at(t)
        canvas.paste(sprite.img, (int(x), int(y)), sprite.img)

    for sprite in right_sprites:
        x, y = sprite.pos_at(t)
        canvas.paste(sprite.img, (int(x), int(y)), sprite.img)

    draw = ImageDraw.Draw(canvas)
    divider_left = width // 2 - divider_width // 2
    draw.rectangle(
        [divider_left, pad, divider_left + divider_width, height - pad],
        fill=divider_color,
    )

    return np.array(canvas, dtype=np.uint8)


def _sprite_init_pos(
    bounds: Tuple[int, int, int, int],
    sprite_w: int,
    sprite_h: int,
) -> Tuple[float, float]:
    left, top, right, bottom = bounds
    max_x = max(left, right - sprite_w)
    max_y = max(top, bottom - sprite_h)
    x = random.uniform(left, max_x) if max_x > left else float(left)
    y = random.uniform(top, max_y) if max_y > top else float(top)
    return x, y


def build_sprites(
    img_paths_left: Sequence[str],
    img_paths_right: Sequence[str],
    *,
    video_width: int,
    video_height: int,
    pad: int,
    speed_min: float,
    speed_max: float,
    occupancy_ratio: float,
    seed: int,
) -> Tuple[List[Sprite], List[Sprite]]:
    """Construct sprite lists for the left and right panels."""
    if speed_min <= 0 or speed_max <= 0:
        raise ValueError("speed must be positive")
    if speed_min > speed_max:
        raise ValueError("speed_min must be <= speed_max")
    if occupancy_ratio <= 0:
        raise ValueError("occupancy must be positive")

    random.seed(seed)

    left_panel = (pad, pad, video_width // 2 - pad, video_height - pad)
    right_panel = (video_width // 2 + pad, pad, video_width - pad, video_height - pad)

    panel_width = max(1, (video_width // 2) - 2 * pad)
    panel_height = max(1, video_height - 2 * pad)
    panel_area = panel_width * panel_height

    n_left = len(img_paths_left)
    n_right = len(img_paths_right)
    if n_left == 0 or n_right == 0:
        raise ValueError("image lists must be non-empty")

    target_area_per_sprite = (panel_area * occupancy_ratio) / float(n_left)

    def make_sprite_list(paths: Sequence[str], panel_bounds: Tuple[int, int, int, int]) -> List[Sprite]:
        sprites: List[Sprite] = []
        for path in paths:
            base_img = load_image_rgba(path)
            scale = compute_scale_for_target_area(base_img.width, base_img.height, target_area_per_sprite)
            scaled_w = max(1, int(round(base_img.width * scale)))
            scaled_h = max(1, int(round(base_img.height * scale)))
            sprite_img = base_img.resize((scaled_w, scaled_h), Image.LANCZOS)

            angle = random.uniform(0.0, 2 * math.pi)
            speed = random.uniform(speed_min, speed_max)
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed

            x0, y0 = _sprite_init_pos(panel_bounds, scaled_w, scaled_h)

            left, top, right, bottom = panel_bounds
            sprite = Sprite(
                img=sprite_img,
                width=scaled_w,
                height=scaled_h,
                min_x=float(left),
                max_x=float(right - scaled_w),
                min_y=float(top),
                max_y=float(bottom - scaled_h),
                x0=clamp(x0, float(left), float(right - scaled_w)),
                y0=clamp(y0, float(top), float(bottom - scaled_h)),
                vx=vx,
                vy=vy,
            )
            sprites.append(sprite)
        return sprites

    left_sprites = make_sprite_list(img_paths_left, left_panel)
    right_sprites = make_sprite_list(img_paths_right, right_panel)
    return left_sprites, right_sprites


def choose_images(
    img_paths: Sequence[str],
    *,
    left_count: int,
    right_count: int,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Select images for left and right panels while dropping one for the right."""
    if left_count <= 0:
        raise ValueError("left_count must be >= 1")
    if not (0 <= right_count < left_count):
        raise ValueError("right_count must satisfy 0 <= right_count < left_count")
    if len(img_paths) < left_count:
        raise RuntimeError(f"画像が不足: {len(img_paths)}枚（最低 {left_count} 枚必要）")

    random.seed(seed)
    chosen = random.sample(list(img_paths), left_count)
    missing_index = random.randrange(left_count)
    missing_path = chosen[missing_index]
    right_list = [path for idx, path in enumerate(chosen) if idx != missing_index]

    print("=== 左（基準）に使う画像 ===")
    for path in chosen:
        print("L:", os.path.basename(path))
    print("=== 右（欠けている1枚） ===")
    print("Missing on right:", os.path.basename(missing_path))

    return chosen, right_list


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="左右2パネルで画像がランダムバウンスする間違い探し動画を生成",
    )
    parser.add_argument("--images", required=True, help="画像フォルダ（6枚以上推奨）")
    parser.add_argument("--out", default="./bounce_spotdiff_90s.mp4", help="出力MP4パス")
    parser.add_argument("--duration", type=float, default=90.0, help="動画秒数（例: 90）")
    parser.add_argument("--fps", type=int, default=30, help="フレームレート（30推奨。60も可）")
    parser.add_argument("--width", type=int, default=1920, help="動画幅（例: 1920）")
    parser.add_argument("--height", type=int, default=1080, help="動画高（例: 1080）")
    parser.add_argument("--left-count", type=int, default=6, help="左パネルの画像枚数（例: 6）")
    parser.add_argument("--right-count", type=int, default=5, help="右パネルの画像枚数（例: 5）")
    parser.add_argument("--speed-min", type=float, default=120.0, help="最低速度 px/s（例: 120）")
    parser.add_argument("--speed-max", type=float, default=280.0, help="最高速度 px/s（例: 280）")
    parser.add_argument("--pad", type=int, default=36, help="外枠パディング（px）")
    parser.add_argument("--occupancy", type=float, default=0.28, help="パネル占有率（0.2〜0.4推奨）")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード（再現用）")
    parser.add_argument("--show-framebox", action="store_true", help="パネル枠をうっすら表示（デバッグ用）")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)

    if args.width < 480 or args.height < 270:
        raise ValueError("動画サイズが小さすぎます（幅>=480, 高>=270 を推奨）")

    img_dir = args.images
    if not os.path.isdir(img_dir):
        raise RuntimeError(f"画像フォルダが見つかりません: {img_dir}")

    img_paths = list_images(img_dir)
    left_paths, right_paths = choose_images(
        img_paths,
        left_count=args.left_count,
        right_count=args.right_count,
        seed=args.seed,
    )

    left_sprites, right_sprites = build_sprites(
        left_paths,
        right_paths,
        video_width=args.width,
        video_height=args.height,
        pad=args.pad,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        occupancy_ratio=args.occupancy,
        seed=args.seed,
    )

    duration = float(args.duration)
    fps = int(args.fps)

    def make_frame(t: float) -> np.ndarray:
        return compose_frame(
            t,
            args.width,
            args.height,
            left_sprites,
            right_sprites,
            pad=args.pad,
            show_framebox=args.show_framebox,
        )

    clip = VideoClip(make_frame, duration=duration)

    print(
        "Rendering to {out} (fps={fps}, duration={duration}s, size={w}x{h}) ...".format(
            out=args.out,
            fps=fps,
            duration=duration,
            w=args.width,
            h=args.height,
        )
    )

    clip.write_videofile(
        args.out,
        fps=fps,
        codec="libx264",
        audio=False,
        preset="medium",
        threads=os.cpu_count() or 4,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )

    print("Done.")


if __name__ == "__main__":
    main()
