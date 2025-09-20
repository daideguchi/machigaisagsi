#!/usr/bin/env python3
"""Generate realistic nostalgic Japanese object images via the local nanobanana config.

This script reads /Users/dd/nanobanana/config.json to obtain the API key and model name.
It then calls the Google Gemini image endpoint to create isolated, transparent PNGs for
classic household items familiar to Japanese seniors.

Usage:
    python3 generate_nostalgia_real_images.py --out-dir nostalgia_real_images

Options:
    --items LIST   Optional comma-separated slugs to limit generation. See ITEM_SPECS below.
    --overwrite    Re-generate even if output file already exists.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
import requests
from PIL import Image

CONFIG_PATH = Path("/Users/dd/nanobanana/config.json")
API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

@dataclass(frozen=True)
class ItemSpec:
    slug: str
    title_ja: str
    prompt: str


ITEM_SPECS: tuple[ItemSpec, ...] = (
    ItemSpec(
        slug="kurodenwa",
        title_ja="黒電話",
        prompt=(
            "Create an ultra-sharp, high-contrast studio product photo of a vintage Japanese rotary phone"
            " from the 1960s. Use professional lighting with rim lighting to enhance edges and definition."
            " Rich black color with vibrant metallic accents, all cords clearly visible. Sharp focus with"
            " enhanced contrast and saturated colors. Deliver as a crystal-clear PNG with perfectly"
            " transparent background, no backdrop, crisp edges, and maximum visual clarity for easy recognition."
        ),
    ),
    ItemSpec(
        slug="chabudai",
        title_ja="ちゃぶ台",
        prompt=(
            "Produce a high-contrast, vibrant product photograph of a classic round wooden chabudai table"
            " from Japanese homes of the 1960s. Rich warm wood tones with enhanced grain visibility,"
            " sharp edges, and professional studio lighting with rim lighting. Three-quarter elevated view"
            " with perfect edge definition. PNG with crystal-clear transparent background and maximum"
            " visual contrast for optimal recognition."
        ),
    ),
    ItemSpec(
        slug="soroban",
        title_ja="そろばん",
        prompt=(
            "Generate a razor-sharp, high-contrast product photo of a traditional Japanese soroban abacus"
            " with rich wooden frame and dark contrasting beads. Enhanced lighting to show clear bead"
            " definition and frame details. Angled top view with all rows clearly visible. Vibrant colors,"
            " sharp edges, perfect transparency, and maximum visual clarity for instant recognition."
        ),
    ),
    ItemSpec(
        slug="hashira_dokei",
        title_ja="柱時計",
        prompt=(
            "Create a high-definition, enhanced-contrast photo of a vintage pendulum wall clock (hashira dokei)."
            " Rich wooden case with vibrant brass pendulum, crystal-clear glass front, sharp clock face details."
            " Professional lighting with rim lighting for maximum edge definition. Straight-on view with"
            " perfect transparency and enhanced visual contrast for easy identification."
        ),
    ),
    ItemSpec(
        slug="record_player",
        title_ja="レコードプレーヤー",
        prompt=(
            "Create a vibrant, high-contrast studio photo of a mid-century Japanese record player with open lid."
            " Rich wooden veneer body, sharp black turntable, colorful vinyl record on platter. Enhanced"
            " lighting with rim lighting for clear edge definition. Maximum color saturation and contrast"
            " with crystal-clear transparent background for optimal visual recognition."
        ),
    ),
    ItemSpec(
        slug="hibachi",
        title_ja="火鉢",
        prompt=(
            "Produce a sharp, high-contrast product photo of a traditional Japanese hibachi charcoal brazier."
            " Rich ceramic body colors with clearly visible metal grate details. Enhanced studio lighting"
            " with rim lighting for perfect edge definition. Vibrant colors, sharp focus, and maximum"
            " contrast with transparent background for easy visual identification."
        ),
    ),
    ItemSpec(
        slug="sentou_oke",
        title_ja="銭湯桶",
        prompt=(
            "Generate a crystal-clear, high-contrast photograph of a classic hinoki wooden bath bucket"
            " (sentou oke). Rich wood grain with enhanced texture visibility, vibrant natural wood colors."
            " Professional lighting with rim lighting for sharp edge definition. Front angle view with"
            " maximum visual clarity and perfect transparent background for optimal recognition."
        ),
    ),
)


def load_config() -> dict:
    if not CONFIG_PATH.is_file():
        sys.exit(f"Config not found: {CONFIG_PATH}")
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if "api_key" not in data or "model" not in data:
        sys.exit("config.json must contain 'api_key' and 'model'")
    return data


def decode_image_data(payload: dict) -> bytes:
    try:
        for candidate in payload.get("candidates", []):
            for part in candidate.get("content", {}).get("parts", []):
                if "inlineData" in part:
                    data_b64 = part["inlineData"]["data"]
                    return base64.b64decode(data_b64)
    except Exception as exc:
        raise ValueError(f"Unexpected response shape: {json.dumps(payload, ensure_ascii=False)[:400]}") from exc
    raise ValueError(f"No inlineData image found in response: {json.dumps(payload, ensure_ascii=False)[:400]}")


def make_transparent(
    image_bytes: bytes,
    base_tolerance: int = 15,
    soften: int = 12,
    white_floor: int = 250,
) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        rgba = img.convert("RGBA")
        arr = np.array(rgba)
        border_pixels = np.concatenate(
            [
                arr[0, :, :3],
                arr[-1, :, :3],
                arr[:, 0, :3],
                arr[:, -1, :3],
            ],
            axis=0,
        ).astype(np.float32)
        if border_pixels.size == 0:
            bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        else:
            bg = np.median(border_pixels, axis=0)
        rgb = arr[..., :3].astype(np.float32)
        diff = np.linalg.norm(rgb - bg, axis=2)
        alpha = arr[..., 3].astype(np.float32)
        hard_clear = diff <= base_tolerance
        near_white = (
            (rgb.max(axis=2) >= white_floor)
            & (rgb.min(axis=2) >= white_floor - 5)
        )
        alpha[hard_clear | near_white] = 0.0
        if soften > 0:
            soft_mask = (diff > base_tolerance) & (diff <= base_tolerance + soften)
            if np.any(soft_mask):
                scale = (diff[soft_mask] - base_tolerance) / float(soften)
                alpha[soft_mask] = alpha[soft_mask] * np.clip(scale, 0.0, 1.0)
        arr[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        out = BytesIO()
        Image.fromarray(arr, mode="RGBA").save(out, format="PNG")
        return out.getvalue()


def generate_image(api_url: str, prompt: str, retries: int = 4, backoff: float = 3.0) -> bytes:
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": prompt + " CRITICAL: Generate on pure white background for perfect transparency processing. No gradients, shadows, or textures in background area. Object must have clear, sharp edges with high contrast against white background."
                    }
                ],
            }
        ],
    }

    last_error: str | None = None
    for attempt in range(1, retries + 1):
        response = requests.post(api_url, json=body, timeout=120)
        if response.ok:
            data = response.json()
            try:
                raw_png = decode_image_data(data)
                return make_transparent(raw_png)
            except ValueError as err:
                last_error = str(err)
        else:
            try:
                payload = response.json()
                last_error = payload.get("error", {}).get("message") or json.dumps(payload)
            except ValueError:
                last_error = response.text

        if attempt < retries:
            time.sleep(backoff * attempt)
        else:
            break

    raise RuntimeError(f"Image generation failed after {retries} attempts: {last_error}")


def ensure_items(selected: Iterable[str] | None) -> list[ItemSpec]:
    if not selected:
        return list(ITEM_SPECS)
    slug_map = {item.slug: item for item in ITEM_SPECS}
    result: list[ItemSpec] = []
    for slug in selected:
        if slug not in slug_map:
            valid = ", ".join(sorted(slug_map))
            raise SystemExit(f"Unknown item slug '{slug}'. Valid options: {valid}")
        result.append(slug_map[slug])
    return result


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate nostalgic object PNGs via nanobanana/Gemini")
    parser.add_argument("--out-dir", default="nostalgia_real_images", help="Output directory for PNGs")
    parser.add_argument("--items", help="Comma-separated list of item slugs to generate", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNGs")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config()
    api_url = API_URL_TEMPLATE.format(model=cfg["model"], api_key=cfg["api_key"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_slugs = [s.strip() for s in args.items.split(",")] if args.items else None
    items = ensure_items(selected_slugs)

    for item in items:
        output_path = out_dir / f"{item.slug}.png"
        if output_path.exists() and not args.overwrite:
            print(f"SKIP {item.slug}: already exists ({output_path})")
            continue

        print(f"Generating {item.title_ja} ({item.slug})...")
        try:
            image_bytes = generate_image(api_url, item.prompt)
        except Exception as exc:
            print(f"  ERROR: {exc}")
            continue

        output_path.write_bytes(image_bytes)
        print(f"  Saved -> {output_path}")

    print("Done.")


if __name__ == "__main__":
    main()
