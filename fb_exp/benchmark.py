#!/usr/bin/env python3
"""
Benchmark suite for the pure-CPU headless GTK3 framebuffer UI parser (all 4 upgrades):
  - Upgrade 1: Contrast-Normalized Glyph-to-Text Reader (accuracy %, atlas KB, median ms over 50 warm runs)
  - Upgrade 2: Delta-Only Output wired to 16x16 zero-copy uint64 tile-diff (median ms over 50 warm runs, delta tokens)
  - Upgrade 3: 2-Level Hierarchical Collapse (Level 0, expand("SIDE"), find("Settings"), token estimate)
  - Upgrade 4: inspect(id) Cropped Visual Fallback (crop dims vs 1280x720, % pixel & VLM patch reduction)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np

from fb_exp.ui_parser import FramebufferUIParser, UIState


# Ground-truth UI strings on Frame 0 (in reading order matching parsed elements)
GROUND_TRUTH_FRAME0: Dict[str, str] = {
    "BAR0": "Deployment Console",
    "BAR1": "Cluster: prod-eu-1",
    "NAV0": "NAVIGATION",
    "NAV1": "Dashboard",
    "NAV2": "Deployments",
    "NAV3": "Analytics",
    "NAV4": "Settings",
    "H1": "Deployment Target Configuration",
    "TXT1": "Configure target cluster endpoint and rollout policy before release.",
    "TXT2": "Settings",
    "INP0": "prod-us-east-1.internal",
    "BTN0": "Submit",
    "BTN1": "Cancel",
    "BTN2": "Settings",
}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def evaluate_accuracy(state: UIState, ground_truth: Dict[str, str]) -> Tuple[float, float, int, int, int, int]:
    """Compute exact character accuracy (1 - CER) and exact word accuracy."""
    total_chars = 0
    total_char_errs = 0
    total_words = 0
    exact_words = 0

    for eid, gt in ground_truth.items():
        pred = state.by_id[eid].text if eid in state.by_id else ""
        total_chars += len(gt)
        total_char_errs += levenshtein(pred, gt)

        gt_words = gt.split()
        pred_words = pred.split()
        total_words += len(gt_words)
        for i, gw in enumerate(gt_words):
            if i < len(pred_words) and pred_words[i] == gw:
                exact_words += 1

    char_acc = max(0.0, 1.0 - total_char_errs / max(1, total_chars)) * 100.0
    word_acc = (exact_words / max(1, total_words)) * 100.0
    return char_acc, word_acc, total_chars - total_char_errs, total_chars, exact_words, total_words


def est_tokens(text: str) -> int:
    return math.ceil(len(text) / 4.0)


def main() -> None:
    f0 = np.load("fb_exp/frame0.npy")
    f1 = np.load("fb_exp/frame1.npy")

    parser = FramebufferUIParser()

    # Warmup (5 runs)
    state0 = None
    for _ in range(5):
        state0 = parser.parse_full(f0)
        deltas, state1, n_dirty = parser.parse_delta(f0, f1, state0)

    # Benchmark Upgrade 1: Full-frame segmentation + glyph-to-text reading (50 warm runs)
    full_times_ms: List[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        state0 = parser.parse_full(f0)
        full_times_ms.append((time.perf_counter() - t0) * 1000.0)

    assert state0 is not None
    char_acc, word_acc, c_ok, c_tot, w_ok, w_tot = evaluate_accuracy(state0, GROUND_TRUTH_FRAME0)

    # Benchmark Upgrade 2: Delta-only update via 16x16 zero-copy uint64 tile-diff (50 warm runs)
    delta_times_ms: List[float] = []
    deltas: List[str] = []
    n_dirty = 0
    for _ in range(50):
        t0 = time.perf_counter()
        deltas, state1, n_dirty = parser.parse_delta(f0, f1, state0)
        delta_times_ms.append((time.perf_counter() - t0) * 1000.0)

    delta_str = "\n".join(deltas)
    level0_str = parser.format_level0(state0)
    expand_side_str = parser.expand(state0, "SIDE")
    find_settings_str = parser.find(state0, "Settings")
    inspect_btn0 = parser.inspect(f0, state0, "BTN0", pad=6)
    inspect_inp0 = parser.inspect(f0, state0, "INP0", pad=6)

    print("=" * 72)
    print("UPGRADE 1: CONTRAST-NORMALIZED GLYPH-TO-TEXT READER")
    print("=" * 72)
    print(f"Atlas memory footprint : {parser.atlas.memory_kb:.2f} KB ({parser.atlas.memory_bytes} bytes, {len(parser.atlas.labels)} templates, int8 16x12)")
    print(f"Exact char accuracy    : {char_acc:.2f}% ({c_ok}/{c_tot} chars)")
    print(f"Exact word accuracy    : {word_acc:.2f}% ({w_ok}/{w_tot} words)")
    print(f"Full-frame latency     : median={np.median(full_times_ms):.2f} ms | p95={np.percentile(full_times_ms, 95):.2f} ms | min={np.min(full_times_ms):.2f} ms (50 warm runs)")
    print("\nPer-element comparison (Frame 0):")
    for eid, gt in GROUND_TRUTH_FRAME0.items():
        pred = state0.by_id[eid].text if eid in state0.by_id else "<MISSING>"
        mark = "OK" if pred == gt else "DIFF"
        print(f"  [{mark:4s}] {eid:5s} GT={gt!r} | PRED={pred!r}")

    print("\n" + "=" * 72)
    print("UPGRADE 2: DELTA-ONLY OUTPUT (16x16 ZERO-COPY UINT64 TILE-DIFF)")
    print("=" * 72)
    print(f"Dirty 16x16 tiles      : {n_dirty} / {(f0.shape[0]//16)*(f0.shape[1]//16)} ({n_dirty / 36.0:.2f}% of screen)")
    print(f"Delta-update latency   : median={np.median(delta_times_ms):.3f} ms | p95={np.percentile(delta_times_ms, 95):.3f} ms | min={np.min(delta_times_ms):.3f} ms (50 warm runs)")
    print(f"Delta output string    : {delta_str}")
    print(f"Delta chars / tokens   : {len(delta_str)} chars (~{est_tokens(delta_str)} tokens @ chars/4)")

    print("\n" + "=" * 72)
    print("UPGRADE 3: 2-LEVEL HIERARCHICAL COLLAPSE (LEVEL 0 + expand + find)")
    print("=" * 72)
    print("--- Level-0 Output ---")
    print(level0_str)
    print(f"Level-0 chars / tokens : {len(level0_str)} chars (~{est_tokens(level0_str)} tokens @ chars/4)")
    print("\n--- expand('SIDE') ---")
    print(expand_side_str)
    print("\n--- find('Settings') ---")
    print(find_settings_str)

    print("\n" + "=" * 72)
    print("UPGRADE 4: inspect(id) CROPPED VISUAL FALLBACK")
    print("=" * 72)
    for info in [inspect_btn0, inspect_inp0]:
        cw, ch = info["crop_dims"]
        fw, fh = info["full_dims"]
        p14_c, p14_f = info["vlm_patches_14"]
        p16_c, p16_f = info["vlm_patches_16"]
        print(
            f"inspect({info['id']!r}) [{info['text']!r}]:\n"
            f"  Crop RGB dims        : {cw}x{ch} ({info['crop_pixels']:,} px) vs Full {fw}x{fh} ({info['full_pixels']:,} px)\n"
            f"  Pixel reduction      : {info['pixel_reduction_pct']:.2f}%\n"
            f"  VLM 14x14 patches    : {p14_c} vs {p14_f} ({info['vlm_14_reduction_pct']:.2f}% token reduction)\n"
            f"  VLM 16x16 patches    : {p16_c} vs {p16_f} ({info['vlm_16_reduction_pct']:.2f}% token reduction)"
        )


if __name__ == "__main__":
    main()
