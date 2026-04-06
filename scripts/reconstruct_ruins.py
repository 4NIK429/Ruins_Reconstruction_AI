"""Ruins reconstruction baseline pipeline.

This script reconstructs plausible building footprints from a single image of ruins.
It generates multiple hypotheses and exports visualization + JSON summaries.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class Hypothesis:
    name: str
    mask: np.ndarray
    score: float
    note: str


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read input image: {path}")
    return image


def extract_edges(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=70, sigmaSpace=70)
    edges = cv2.Canny(denoised, threshold1=60, threshold2=160)
    return edges


def estimate_base_mask(image_bgr: np.ndarray, edges: np.ndarray, min_area: int) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Blend texture + edge evidence to isolate stone/architectural fragments.
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5,
    )
    blended = cv2.bitwise_or(adaptive, edges)

    contours, _ = cv2.findContours(blended, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)

    # Smooth small holes inside connected ruins.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def complete_by_closure(mask: np.ndarray, kernel: int, iters: int) -> np.ndarray:
    k = np.ones((kernel, kernel), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=iters)
    return closed


def reflect_symmetry(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    left = mask[:, : w // 2]
    reflected = cv2.flip(left, 1)

    symmetric = np.zeros_like(mask)
    symmetric[:, : w // 2] = left

    right_start = w // 2
    right_width = w - right_start
    symmetric[:, right_start:] = reflected[:, :right_width]

    return cv2.max(mask, symmetric)


def calc_score(base_mask: np.ndarray, candidate_mask: np.ndarray) -> float:
    base_area = float(np.count_nonzero(base_mask))
    cand_area = float(np.count_nonzero(candidate_mask))

    if cand_area == 0:
        return 0.0

    coverage = base_area / cand_area
    penalty = abs(cand_area - base_area) / max(base_area, 1.0)
    score = max(0.0, min(1.0, 0.65 * coverage + 0.35 * (1.0 - min(penalty, 1.0))))
    return round(score, 3)


def build_hypotheses(base_mask: np.ndarray, close_kernel: int, use_symmetry: bool) -> Dict[str, Hypothesis]:
    conservative = complete_by_closure(base_mask, kernel=max(3, close_kernel - 4), iters=1)
    balanced = complete_by_closure(base_mask, kernel=close_kernel, iters=2)
    ambitious = complete_by_closure(base_mask, kernel=close_kernel + 6, iters=3)

    if use_symmetry:
        balanced = reflect_symmetry(balanced)
        ambitious = reflect_symmetry(ambitious)

    candidates = {
        "conservative": Hypothesis(
            name="conservative",
            mask=conservative,
            score=calc_score(base_mask, conservative),
            note="minimal interpolation from observed remnants",
        ),
        "balanced": Hypothesis(
            name="balanced",
            mask=balanced,
            score=calc_score(base_mask, balanced),
            note="recommended compromise between preservation and completion",
        ),
        "ambitious": Hypothesis(
            name="ambitious",
            mask=ambitious,
            score=calc_score(base_mask, ambitious),
            note="higher completion with stronger geometric assumptions",
        ),
    }
    return candidates


def mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def make_overlay(image_bgr: np.ndarray, hypotheses: Dict[str, Hypothesis]) -> np.ndarray:
    overlay = image_bgr.copy()
    palette = {
        "conservative": (0, 255, 255),
        "balanced": (0, 200, 0),
        "ambitious": (0, 0, 255),
    }

    for name, hyp in hypotheses.items():
        color = palette[name]
        contours, _ = cv2.findContours(hyp.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, thickness=2)

    return cv2.addWeighted(image_bgr, 0.7, overlay, 0.3, 0)


def save_outputs(
    image_path: Path,
    out_dir: Path,
    site_name: str,
    edges: np.ndarray,
    base_mask: np.ndarray,
    hypotheses: Dict[str, Hypothesis],
    overlay: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    cv2.imwrite(str(out_dir / f"{stem}_edges.png"), edges)
    cv2.imwrite(str(out_dir / f"{stem}_base_mask.png"), base_mask)

    for name, hyp in hypotheses.items():
        cv2.imwrite(str(out_dir / f"{stem}_{name}_mask.png"), hyp.mask)

    cv2.imwrite(str(out_dir / f"{stem}_overlay.png"), overlay)

    report = {
        "site_name": site_name,
        "source_image": str(image_path),
        "hypotheses": {
            name: {
                "score": hyp.score,
                "note": hyp.note,
                "area_pixels": int(np.count_nonzero(hyp.mask)),
                "bbox_xyxy": mask_bbox(hyp.mask),
            }
            for name, hyp in hypotheses.items()
        },
    }

    with (out_dir / f"{stem}_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Virtual ruins reconstruction baseline")
    parser.add_argument("--image", type=Path, required=True, help="Input ruins image path")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reconstruction"))
    parser.add_argument("--site-name", type=str, default="Unknown Site")
    parser.add_argument("--min-area", type=int, default=120)
    parser.add_argument("--close-kernel", type=int, default=9)
    parser.add_argument("--use-symmetry", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image = load_image(args.image)
    edges = extract_edges(image)
    base_mask = estimate_base_mask(image, edges, min_area=args.min_area)
    hypotheses = build_hypotheses(
        base_mask,
        close_kernel=max(3, args.close_kernel),
        use_symmetry=args.use_symmetry,
    )
    overlay = make_overlay(image, hypotheses)

    save_outputs(
        image_path=args.image,
        out_dir=args.out_dir,
        site_name=args.site_name,
        edges=edges,
        base_mask=base_mask,
        hypotheses=hypotheses,
        overlay=overlay,
    )

    best = max(hypotheses.values(), key=lambda h: h.score)
    print(
        f"Reconstruction completed for {args.image}. "
        f"Best hypothesis='{best.name}' score={best.score}"
    )


if __name__ == "__main__":
    main()
