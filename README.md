# tbn

WM-agnostic, pure-CPU framebuffer UI parser with a **Zig 0.17.1** SIMD hot path (`libui_parser.so`) and a Python/NumPy benchmark harness.

## Architecture

- **`fb_exp/ui_core.zig`** — Zero-heap-allocation (`std.heap.FixedBufferAllocator` over a static 4 MB BSS arena), bounds-checked Zig 0.17.1 core compiled as a C ABI shared library:
  - `@Vector(16, u8)` SIMD 16×16 tile-diff (`tile_diff_16x16`)
  - Window & region segmentation (`BAR`, `SIDE`, `MAIN`) and widget/text extraction (`parse_and_read_frame`, `parse_and_read_region`)
  - Contrast-normalized glyph resampling, `@Vector(8, f32)` SIMD `i8` font-atlas dot-product matching, valley-restricted DP touching-glyph splitter, and raw-alpha dot-above-stem refinement (`i` vs `l`/`I`)
- **`fb_exp/ui_parser.py`** — One-time Cairo `int8` font atlas builder (`39.58 KB`, 210 `16×12` templates), `ctypes` bindings to `libui_parser.so`, 2-level hierarchical collapse (`format_level0`, `expand`, `find`), delta-only output (`parse_delta`), and cropped visual fallback (`inspect`).
- **`fb_exp/capture_frames.py`** — Headless `Xvfb` (`1280×720x24`) + GTK3 test harness that captures `frame0.npy` and `frame1.npy` (mutating `Submit` → `Submitted`).
- **`fb_exp/benchmark.py`** — 50-run warm benchmark suite measuring full-frame latency, delta latency, exact character/word accuracy, token estimates, and `inspect()` pixel/patch reduction.

## Build & Run

Requires **Zig 0.17.1** and Python 3 (`numpy`, `pycairo`, `pillow`, `PyGObject`, `Xvfb` for frame capture).

```bash
# 1. Run Zig unit tests
zig test fb_exp/ui_core.zig

# 2. Build the stripped shared library (95.35 KB)
zig build-lib fb_exp/ui_core.zig -dynamic -O ReleaseFast -fstrip -femit-bin=fb_exp/libui_parser.so

# (Optional) Build with runtime safety checks enabled
zig build-lib fb_exp/ui_core.zig -dynamic -O ReleaseSafe -femit-bin=fb_exp/libui_parser.so

# 3. Capture headless GTK3 test frames (frame0.npy / frame1.npy)
python3 fb_exp/capture_frames.py

# 4. Run the 50-run warm benchmark
python3 -m fb_exp.benchmark
```

## Verified Benchmark Results (50 Warm Runs, Pure CPU)

| Metric | Python/NumPy Baseline | Zig 0.17.1 (`ReleaseSafe`) | Zig 0.17.1 (`ReleaseFast`) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| Full-frame (`parse_full`) | 44.06 ms | 5.50 ms | **5.18 ms** (min 4.98 ms) | **8.51×** |
| Delta-update (`parse_delta`, 12/3,600 tiles) | 3.40 ms | 0.638 ms | **0.611 ms** (min 0.567 ms) | **5.56×** |
| Exact character accuracy | 97.85% | 99.14% (231/233) | **99.14%** (231/233) | — |
| Exact word accuracy | 84.62% | 92.31% (24/26) | **92.31%** (24/26) | — |
| Stripped library size | — | — | **95.35 KB** | — |

- **Font atlas footprint:** `39.58 KB` (`40,530` bytes, 210 `int8` `16×12` templates)
- **Level-0 collapsed output:** `430` chars (`~108` tokens)
- **Delta-only output:** `~11` tokens (`~BTN0:"Submit"->"Submitted"(374,282,156,46)`)
- **`inspect("BTN0")` crop:** `168×58` px (**98.94%** pixel reduction vs `1280×720`)
