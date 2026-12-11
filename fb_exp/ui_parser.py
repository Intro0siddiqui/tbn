#!/usr/bin/env python3
"""
Pure-CPU, WM-agnostic headless GTK3 framebuffer UI parser with 4 upgrades:
  1. Contrast-Normalized Glyph-to-Text Reader (Zig SIMD hot path, <50 KB font atlas)
  2. Delta-Only Output wired to 16x16 SIMD tile-diff (Zig)
  3. 2-Level Hierarchical Collapse (Level 0 + expand(region) + find(query))
  4. inspect(id) Cropped Visual Fallback
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cairo
import numpy as np


# Canonical glyph patch size
PATCH_H = 16
PATCH_W = 12
PATCH_DIM = PATCH_H * PATCH_W
ASC_TOP_TARGET = 1.5
BASE_BOT_TARGET = 12.0
ASC_H_TARGET = BASE_BOT_TARGET - ASC_TOP_TARGET  # 10.5 px

_DST_Y = np.arange(PATCH_H, dtype=np.float32)
_DST_X = np.arange(PATCH_W, dtype=np.float32)
_DST_X_CENTERED = _DST_X - 0.5 * (PATCH_W - 1)

ATLAS_CHARS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ".-:,/_()"
)

_ROLE_NAMES = ("TITLE", "META", "NAV", "H1", "TXT", "INP", "BTN")
_REGION_NAMES = ("BAR", "SIDE", "MAIN")


# ---------------------------------------------------------------------------
# C ABI bindings for fb_exp/libui_parser.so (compiled from ui_core.zig)
# ---------------------------------------------------------------------------

class _BBoxC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("w", ctypes.c_int32),
        ("h", ctypes.c_int32),
    ]


class _TileDiffResultC(ctypes.Structure):
    _fields_ = [
        ("num_dirty", ctypes.c_int32),
        ("dx0", ctypes.c_int32),
        ("dy0", ctypes.c_int32),
        ("dx1", ctypes.c_int32),
        ("dy1", ctypes.c_int32),
    ]


class _UIElementC(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_uint8),
        ("region", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
        ("id_len", ctypes.c_uint8),
        ("id", ctypes.c_char * 16),
        ("bbox", _BBoxC),
        ("text_len", ctypes.c_uint16),
        ("text", ctypes.c_char * 256),
    ]


class _ParseFrameResultC(ctypes.Structure):
    _fields_ = [
        ("window_bbox", _BBoxC),
        ("bar_bbox", _BBoxC),
        ("side_bbox", _BBoxC),
        ("main_bbox", _BBoxC),
        ("num_elements", ctypes.c_int32),
    ]


def _load_zig_lib() -> ctypes.CDLL:
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libui_parser.so")
    lib = ctypes.CDLL(so_path)

    lib.tile_diff_16x16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tile_diff_16x16.restype = _TileDiffResultC

    lib.parse_and_read_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(_UIElementC),
        ctypes.c_int32,
    ]
    lib.parse_and_read_frame.restype = _ParseFrameResultC

    lib.parse_and_read_region.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        _BBoxC,
        _BBoxC,
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.parse_and_read_region.restype = ctypes.c_int32

    return lib


# ---------------------------------------------------------------------------
# Font Atlas Construction (one-time startup via Cairo)
# ---------------------------------------------------------------------------

def _render_cairo_text(
    text: str,
    family: str,
    bold: bool,
    size_px: float,
    canvas_w: int = 48,
    canvas_h: int = 36,
) -> np.ndarray:
    """Render text to a float32 alpha mask [0, 1] using Cairo."""
    surf = cairo.ImageSurface(cairo.FORMAT_A8, canvas_w, canvas_h)
    ctx = cairo.Context(surf)
    fo = cairo.FontOptions()
    fo.set_hint_style(cairo.HINT_STYLE_SLIGHT)
    fo.set_antialias(cairo.ANTIALIAS_GRAY)
    ctx.set_font_options(fo)
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size_px)
    ctx.move_to(4, 26)
    ctx.show_text(text)
    surf.flush()
    stride = surf.get_stride()
    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape(canvas_h, stride)[:, :canvas_w]
    return buf.astype(np.float32) * (1.0 / 255.0)


def _resample_line_vertical(alpha_line: np.ndarray, asc_top: float, base_bot: float) -> Tuple[np.ndarray, float]:
    lh, lw = alpha_line.shape
    asc_h = max(base_bot - asc_top, 4.0)
    scale = ASC_H_TARGET / asc_h

    src_y = asc_top + (_DST_Y - ASC_TOP_TARGET) / scale
    y0 = np.floor(src_y).astype(np.int32)
    wy = (src_y - y0)[:, None]
    y1 = y0 + 1

    vy0 = ((y0 >= 0) & (y0 < lh))[:, None]
    vy1 = ((y1 >= 0) & (y1 < lh))[:, None]
    y0c = np.clip(y0, 0, lh - 1)
    y1c = np.clip(y1, 0, lh - 1)

    line_16 = (
        alpha_line[y0c] * vy0 * (1.0 - wy)
        + alpha_line[y1c] * vy1 * wy
    )
    return line_16, scale


def _batch_sample_horizontal(
    line_16: np.ndarray,
    spans: List[Tuple[int, int]],
    scale: float,
) -> np.ndarray:
    K = len(spans)
    if K == 0:
        return np.empty((0, PATCH_H, PATCH_W), dtype=np.float32)

    lw = line_16.shape[1]
    sp = np.asarray(spans, dtype=np.float32)
    x0s = sp[:, 0:1]
    x1s = sp[:, 1:2]
    gws = np.maximum(x1s - x0s, 1.0)
    scale_x = np.minimum(scale, 11.5 / gws)
    g_cx = 0.5 * (x0s + x1s - 1.0)

    src_x = g_cx + _DST_X_CENTERED[None, :] / scale_x
    ix0 = np.floor(src_x).astype(np.int32)
    wx = src_x - ix0
    ix1 = ix0 + 1

    x0_i = x0s.astype(np.int32)
    x1_i = x1s.astype(np.int32)
    vx0 = (ix0 >= x0_i) & (ix0 < x1_i) & (ix0 >= 0) & (ix0 < lw)
    vx1 = (ix1 >= x0_i) & (ix1 < x1_i) & (ix1 >= 0) & (ix1 < lw)

    ix0c = np.clip(ix0, 0, lw - 1)
    ix1c = np.clip(ix1, 0, lw - 1)

    v0 = line_16[:, ix0c].transpose(1, 0, 2) * vx0[:, None, :]
    v1 = line_16[:, ix1c].transpose(1, 0, 2) * vx1[:, None, :]
    patches = v0 * (1.0 - wx[:, None, :]) + v1 * wx[:, None, :]

    peaks = patches.max(axis=(1, 2), keepdims=True)
    peaks = np.where(peaks > 1e-4, peaks, 1.0)
    patches *= 1.0 / peaks
    return patches


class GlyphAtlas:
    """
    Tiny contrast-normalized font atlas (<50 KB in RAM).
    Stores quantized int8 zero-mean unit-L2 templates of shape (N, 192).
    """

    def __init__(
        self,
        font_specs: Tuple[Tuple[str, bool, float], ...] = (
            ("DejaVu Sans", False, 13.0),
            ("DejaVu Sans", True, 13.0),
            ("DejaVu Sans", True, 18.0),
        ),
    ):
        templates = []
        labels = []
        for family, bold, size_px in font_specs:
            ref_H = _render_cairo_text("H", family, bold, size_px)
            ref_l = _render_cairo_text("l", family, bold, size_px)
            ys_H = np.where(ref_H.max(axis=1) > 0.25)[0]
            ys_l = np.where(ref_l.max(axis=1) > 0.25)[0]
            asc_top = float(min(ys_H[0], ys_l[0]))
            base_bot = float(ys_H[-1])

            for ch in ATLAS_CHARS:
                img = _render_cairo_text(ch, family, bold, size_px)
                col_max = img.max(axis=0)
                xs = np.where(col_max > 0.28)[0]
                if len(xs) == 0:
                    xs = np.where(col_max > 0.08)[0]
                if len(xs) == 0:
                    continue
                gx0, gx1 = int(xs[0]), int(xs[-1]) + 1
                line_16, scale = _resample_line_vertical(img, asc_top, base_bot)
                patch = _batch_sample_horizontal(line_16, [(gx0, gx1)], scale)[0]
                vec = patch.reshape(-1)
                vec = vec - vec.mean()
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    vec = vec / norm
                templates.append(vec)
                labels.append(ch)

        mat = np.stack(templates, axis=0)
        self.templates_i8: np.ndarray = np.ascontiguousarray(
            np.clip(np.round(mat * 127.0), -127, 127).astype(np.int8)
        )
        self.labels: str = "".join(labels)

    @property
    def memory_bytes(self) -> int:
        return int(self.templates_i8.nbytes + len(self.labels))

    @property
    def memory_kb(self) -> float:
        return self.memory_bytes / 1024.0


# ---------------------------------------------------------------------------
# UI State & Zig-backed FramebufferUIParser
# ---------------------------------------------------------------------------

@dataclass
class UIElement:
    id: str
    role: str          # TITLE, META, NAV, H1, TXT, INP, BTN
    region: str        # BAR, SIDE, MAIN
    text: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    active: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)


@dataclass
class UIState:
    window_bbox: Tuple[int, int, int, int]
    regions: Dict[str, Tuple[int, int, int, int]]
    elements: List[UIElement] = field(default_factory=list)
    by_id: Dict[str, UIElement] = field(default_factory=dict)

    def add(self, el: UIElement) -> None:
        self.elements.append(el)
        self.by_id[el.id] = el


class FramebufferUIParser:
    """WM-agnostic pure-CPU framebuffer UI parser backed by Zig SIMD shared library."""

    _MAX_ELEMENTS = 128

    def __init__(self, atlas: Optional[GlyphAtlas] = None):
        self.atlas = atlas if atlas is not None else GlyphAtlas()
        self._lib = _load_zig_lib()
        self._atlas_ptr = ctypes.c_void_p(self.atlas.templates_i8.ctypes.data)
        self._labels_bytes = self.atlas.labels.encode("ascii")
        self._num_templates = len(self.atlas.labels)
        self._el_buf = (_UIElementC * self._MAX_ELEMENTS)()
        self._text_buf = ctypes.create_string_buffer(256)

    def parse_full(self, frame: np.ndarray) -> UIState:
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        H, W, _ = frame.shape
        res = self._lib.parse_and_read_frame(
            ctypes.c_void_p(frame.ctypes.data),
            W,
            H,
            self._atlas_ptr,
            self._labels_bytes,
            self._num_templates,
            self._el_buf,
            self._MAX_ELEMENTS,
        )

        win_bbox = (res.window_bbox.x, res.window_bbox.y, res.window_bbox.w, res.window_bbox.h)
        regions = {
            "BAR": (res.bar_bbox.x, res.bar_bbox.y, res.bar_bbox.w, res.bar_bbox.h),
            "SIDE": (res.side_bbox.x, res.side_bbox.y, res.side_bbox.w, res.side_bbox.h),
            "MAIN": (res.main_bbox.x, res.main_bbox.y, res.main_bbox.w, res.main_bbox.h),
        }
        state = UIState(window_bbox=win_bbox, regions=regions)

        for i in range(res.num_elements):
            c_el = self._el_buf[i]
            eid = c_el.id[: c_el.id_len].decode("ascii")
            text = c_el.text[: c_el.text_len].decode("ascii")
            bbox = (c_el.bbox.x, c_el.bbox.y, c_el.bbox.w, c_el.bbox.h)
            state.add(UIElement(
                id=eid,
                role=_ROLE_NAMES[c_el.role],
                region=_REGION_NAMES[c_el.region],
                text=text,
                bbox=bbox,
                active=bool(c_el.active),
            ))
        return state

    # ------------------------------------------------------------------
    # Upgrade 2: Delta-Only Output Wired to 16x16 SIMD Tile-Diff (Zig)
    # ------------------------------------------------------------------
    def parse_delta(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_state: UIState,
    ) -> Tuple[List[str], UIState, int]:
        if not prev_frame.flags["C_CONTIGUOUS"]:
            prev_frame = np.ascontiguousarray(prev_frame)
        if not curr_frame.flags["C_CONTIGUOUS"]:
            curr_frame = np.ascontiguousarray(curr_frame)

        H, W, _ = curr_frame.shape
        diff = self._lib.tile_diff_16x16(
            ctypes.c_void_p(prev_frame.ctypes.data),
            ctypes.c_void_p(curr_frame.ctypes.data),
            W,
            H,
            None,
            None,
            0,
        )
        num_dirty = int(diff.num_dirty)
        if num_dirty == 0:
            return [], prev_state, 0

        dx0, dy0, dx1, dy1 = diff.dx0, diff.dy0, diff.dx1, diff.dy1
        curr_ptr = ctypes.c_void_p(curr_frame.ctypes.data)

        deltas: List[str] = []
        new_state = UIState(window_bbox=prev_state.window_bbox, regions=prev_state.regions)

        for el in prev_state.elements:
            ex, ey, ew, eh = el.bbox
            if (ex < dx1) and (ex + ew > dx0) and (ey < dy1) and (ey + eh > dy0):
                rx, ry, rw, rh = prev_state.regions[el.region]
                use_el_bg = 1 if (el.role in ("BTN", "INP") or el.active) else 0
                tlen = self._lib.parse_and_read_region(
                    curr_ptr,
                    W,
                    H,
                    _BBoxC(ex, ey, ew, eh),
                    _BBoxC(rx, ry, rw, rh),
                    use_el_bg,
                    4,
                    self._atlas_ptr,
                    self._labels_bytes,
                    self._num_templates,
                    self._text_buf,
                    256,
                )
                new_text = self._text_buf.raw[:tlen].decode("ascii")
                new_el = UIElement(
                    id=el.id,
                    role=el.role,
                    region=el.region,
                    text=new_text,
                    bbox=el.bbox,
                    active=el.active,
                )
                if new_text != el.text:
                    deltas.append(f'~{el.id}:"{el.text}"->"{new_text}"({ex},{ey},{ew},{eh})')
                new_state.add(new_el)
            else:
                new_state.add(el)

        return deltas, new_state, num_dirty

    # ------------------------------------------------------------------
    # Upgrade 3: 2-Level Hierarchical Collapse (Level 0 + expand + find)
    # ------------------------------------------------------------------
    @staticmethod
    def format_level0(state: UIState) -> str:
        lines: List[str] = []
        wx, wy, ww, wh = state.window_bbox
        lines.append(f"WIN({wx},{wy},{ww},{wh})")

        bar_items = [e for e in state.elements if e.region == "BAR"]
        title_str = bar_items[0].text if bar_items else ""
        lines.append(f'BAR[{len(bar_items)} items, title="{title_str}"]')

        side_items = [e for e in state.elements if e.region == "SIDE"]
        active_items = [e.text for e in side_items if e.active]
        active_str = active_items[0] if active_items else "none"
        lines.append(f'SIDE[{len(side_items)} items, active="{active_str}"]')

        main_items = [e for e in state.elements if e.region == "MAIN"]
        main_parts = []
        for e in main_items:
            x, y, w, h = e.bbox
            main_parts.append(f'{e.id}:"{e.text}"({x},{y},{w},{h})')
        lines.append("MAIN: " + " | ".join(main_parts))
        return "\n".join(lines)

    @staticmethod
    def expand(state: UIState, region: str) -> str:
        reg = region.upper()
        items = [e for e in state.elements if e.region == reg]
        if not items:
            return f"{reg}[0 items]"
        lines = [f"{reg} ({len(items)} items):"]
        for e in items:
            cx, cy = e.center
            x, y, w, h = e.bbox
            act = " [ACTIVE]" if e.active else ""
            lines.append(f'  {e.id} "{e.text}"{act} click=({cx},{cy}) bbox=({x},{y},{w},{h})')
        return "\n".join(lines)

    @staticmethod
    def find(state: UIState, query: str) -> str:
        q = query.lower()
        matches = [e for e in state.elements if q in e.text.lower()]
        if not matches:
            return f'find("{query}"): 0 matches'
        lines = [f'find("{query}") -> {len(matches)} matches:']
        for e in matches:
            cx, cy = e.center
            x, y, w, h = e.bbox
            lines.append(f'  {e.id} [{e.region}/{e.role}] "{e.text}" click=({cx},{cy}) bbox=({x},{y},{w},{h})')
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Upgrade 4: inspect(id) Cropped Visual Fallback
    # ------------------------------------------------------------------
    @staticmethod
    def inspect(frame: np.ndarray, state: UIState, element_id: str, pad: int = 6) -> Dict[str, object]:
        if element_id not in state.by_id:
            raise KeyError(f"Unknown element id: {element_id}")
        el = state.by_id[element_id]
        H, W, _ = frame.shape
        x, y, w, h = el.bbox
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(W, x + w + pad)
        y1 = min(H, y + h + pad)
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        ch, cw, _ = crop.shape

        full_px = W * H
        crop_px = cw * ch
        px_reduction_pct = (1.0 - crop_px / full_px) * 100.0

        full_patches_14 = math.ceil(W / 14) * math.ceil(H / 14)
        crop_patches_14 = math.ceil(cw / 14) * math.ceil(ch / 14)
        vlm_14_reduction_pct = (1.0 - crop_patches_14 / full_patches_14) * 100.0

        full_patches_16 = math.ceil(W / 16) * math.ceil(H / 16)
        crop_patches_16 = math.ceil(cw / 16) * math.ceil(ch / 16)
        vlm_16_reduction_pct = (1.0 - crop_patches_16 / full_patches_16) * 100.0

        return {
            "id": element_id,
            "text": el.text,
            "crop_rgb": crop,
            "crop_bbox": (x0, y0, cw, ch),
            "crop_dims": (cw, ch),
            "full_dims": (W, H),
            "crop_pixels": crop_px,
            "full_pixels": full_px,
            "pixel_reduction_pct": px_reduction_pct,
            "vlm_patches_14": (crop_patches_14, full_patches_14),
            "vlm_14_reduction_pct": vlm_14_reduction_pct,
            "vlm_patches_16": (crop_patches_16, full_patches_16),
            "vlm_16_reduction_pct": vlm_16_reduction_pct,
        }
