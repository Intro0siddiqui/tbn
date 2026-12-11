const std = @import("std");

pub const PATCH_H: usize = 16;
pub const PATCH_W: usize = 12;
pub const PATCH_DIM: usize = PATCH_H * PATCH_W; // 192
const ASC_TOP_TARGET: f32 = 1.5;
const BASE_BOT_TARGET: f32 = 12.0;
const ASC_H_TARGET: f32 = BASE_BOT_TARGET - ASC_TOP_TARGET; // 10.5

pub const ROLE_TITLE: u8 = 0;
pub const ROLE_META: u8 = 1;
pub const ROLE_NAV: u8 = 2;
pub const ROLE_H1: u8 = 3;
pub const ROLE_TXT: u8 = 4;
pub const ROLE_INP: u8 = 5;
pub const ROLE_BTN: u8 = 6;

pub const REGION_BAR: u8 = 0;
pub const REGION_SIDE: u8 = 1;
pub const REGION_MAIN: u8 = 2;

pub const BBox = extern struct {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
};

pub const TileDiffResult = extern struct {
    num_dirty: i32,
    dx0: i32,
    dy0: i32,
    dx1: i32,
    dy1: i32,
};

pub const UIElementC = extern struct {
    role: u8,
    region: u8,
    active: u8,
    id_len: u8,
    id: [16]u8,
    bbox: BBox,
    text_len: u16,
    text: [256]u8,
};

pub const ParseFrameResult = extern struct {
    window_bbox: BBox,
    bar_bbox: BBox,
    side_bbox: BBox,
    main_bbox: BBox,
    num_elements: i32,
};

const Run = struct {
    s: usize,
    e: usize,
};

const AtlasView = struct {
    templates: []const i8,
    labels: []const u8,
    num_templates: usize,
};

// Fixed 4 MB scratch arena in BSS — zero per-frame heap allocations.
var scratch_backing: [4 * 1024 * 1024]u8 align(64) = undefined;

// ---------------------------------------------------------------------------
// 1. SIMD 16x16 Tile-Diff (AVX2 32-byte + 16-byte loads per 48-byte RGB row)
// ---------------------------------------------------------------------------

export fn tile_diff_16x16(
    prev_rgb: [*]const u8,
    curr_rgb: [*]const u8,
    width: i32,
    height: i32,
    dirty_mask_out: ?[*]u8,
    dirty_tiles_out: ?[*]u32,
    max_dirty_tiles: i32,
) callconv(.c) TileDiffResult {
    if (width <= 0 or height <= 0) {
        return .{ .num_dirty = 0, .dx0 = 0, .dy0 = 0, .dx1 = 0, .dy1 = 0 };
    }
    const w: usize = @intCast(width);
    const h: usize = @intCast(height);
    const tiles_x: usize = w / 16;
    const tiles_y: usize = h / 16;
    const row_stride: usize = w * 3;
    const total_bytes: usize = h * row_stride;

    const prev_slice = prev_rgb[0..total_bytes];
    const curr_slice = curr_rgb[0..total_bytes];

    const Vec32 = @Vector(32, u8);
    const Vec16 = @Vector(16, u8);
    const zero32: Vec32 = @splat(0);
    const zero16: Vec16 = @splat(0);

    var num_dirty: i32 = 0;
    var min_tx: usize = tiles_x;
    var max_tx: usize = 0;
    var min_ty: usize = tiles_y;
    var max_ty: usize = 0;

    const max_list: usize = if (max_dirty_tiles > 0) @intCast(max_dirty_tiles) else 0;

    for (0..tiles_y) |ty| {
        const base_y = ty * 16;
        for (0..tiles_x) |tx| {
            const tile_idx = ty * tiles_x + tx;
            const base_x_bytes = tx * 48; // 16 px * 3 bytes/px = 48 bytes
            var is_dirty = false;

            var r: usize = 0;
            while (r < 16) : (r += 1) {
                const off = (base_y + r) * row_stride + base_x_bytes;
                const p0: Vec32 = prev_slice[off..][0..32].*;
                const c0: Vec32 = curr_slice[off..][0..32].*;
                const p1: Vec16 = prev_slice[off + 32 ..][0..16].*;
                const c1: Vec16 = curr_slice[off + 32 ..][0..16].*;

                if (@reduce(.Or, (p0 ^ c0) != zero32) or @reduce(.Or, (p1 ^ c1) != zero16)) {
                    is_dirty = true;
                    break;
                }
            }

            if (dirty_mask_out) |mask_ptr| {
                mask_ptr[tile_idx] = if (is_dirty) 1 else 0;
            }

            if (is_dirty) {
                if (dirty_tiles_out) |list_ptr| {
                    const idx_u: usize = @intCast(num_dirty);
                    if (idx_u < max_list) {
                        list_ptr[idx_u] = @intCast(tile_idx);
                    }
                }
                num_dirty += 1;
                if (tx < min_tx) min_tx = tx;
                if (tx > max_tx) max_tx = tx;
                if (ty < min_ty) min_ty = ty;
                if (ty > max_ty) max_ty = ty;
            }
        }
    }

    if (num_dirty == 0) {
        return .{ .num_dirty = 0, .dx0 = 0, .dy0 = 0, .dx1 = 0, .dy1 = 0 };
    }

    return .{
        .num_dirty = num_dirty,
        .dx0 = @intCast(min_tx * 16),
        .dy0 = @intCast(min_ty * 16),
        .dx1 = @intCast((max_tx + 1) * 16),
        .dy1 = @intCast((max_ty + 1) * 16),
    };
}

// ---------------------------------------------------------------------------
// 2. Utility helpers (median, 1D runs, contrast alpha)
// ---------------------------------------------------------------------------

inline fn pxAt(frame: []const u8, w: usize, x: usize, y: usize) [3]u8 {
    const off = (y * w + x) * 3;
    return .{ frame[off], frame[off + 1], frame[off + 2] };
}

inline fn absDiffU8(a: u8, b: u8) u8 {
    return if (a >= b) a - b else b - a;
}

fn medianU8(vals: []u8) u8 {
    if (vals.len == 0) return 0;
    std.mem.sort(u8, vals, {}, std.sort.asc(u8));
    const mid = vals.len / 2;
    if (vals.len % 2 == 1) {
        return vals[mid];
    } else {
        const sum: u16 = @as(u16, vals[mid - 1]) + @as(u16, vals[mid]);
        return @intCast(sum / 2);
    }
}

fn medianUsizeF32(vals: []usize) f32 {
    if (vals.len == 0) return 0.0;
    std.mem.sort(usize, vals, {}, std.sort.asc(usize));
    const mid = vals.len / 2;
    if (vals.len % 2 == 1) {
        return @floatFromInt(vals[mid]);
    } else {
        return 0.5 * (@as(f32, @floatFromInt(vals[mid - 1])) + @as(f32, @floatFromInt(vals[mid])));
    }
}

fn dominantBg(frame: []const u8, fw: usize, bx: usize, by: usize, bw: usize, bh: usize) [3]u8 {
    const sy = @max(@as(usize, 1), bh / 12);
    const sx = @max(@as(usize, 1), bw / 12);
    var rs: [512]u8 = undefined;
    var gs: [512]u8 = undefined;
    var bs: [512]u8 = undefined;
    var n: usize = 0;

    var y: usize = 0;
    while (y < bh) : (y += sy) {
        var x: usize = 0;
        while (x < bw) : (x += sx) {
            if (n < 512) {
                const p = pxAt(frame, fw, bx + x, by + y);
                rs[n] = p[0];
                gs[n] = p[1];
                bs[n] = p[2];
                n += 1;
            }
        }
    }
    return .{ medianU8(rs[0..n]), medianU8(gs[0..n]), medianU8(bs[0..n]) };
}

fn borderBg(frame: []const u8, fw: usize, bx: usize, by: usize, bw: usize, bh: usize, alloc: std.mem.Allocator) [3]u8 {
    // Median of top 2 rows and bottom 2 rows (exact match to Python _read_element_text)
    const top_rows = @min(@as(usize, 2), bh);
    const bot_start = if (bh >= 2) bh - 2 else 0;
    const bot_rows = bh - bot_start;
    const cap = (top_rows + bot_rows) * bw;
    if (cap == 0) return .{ 0, 0, 0 };

    const rs = alloc.alloc(u8, cap) catch return dominantBg(frame, fw, bx, by, bw, bh);
    const gs = alloc.alloc(u8, cap) catch return dominantBg(frame, fw, bx, by, bw, bh);
    const bs = alloc.alloc(u8, cap) catch return dominantBg(frame, fw, bx, by, bw, bh);
    var n: usize = 0;

    for (0..top_rows) |ry| {
        const row_off = ((by + ry) * fw + bx) * 3;
        for (0..bw) |rx| {
            const off = row_off + rx * 3;
            rs[n] = frame[off];
            gs[n] = frame[off + 1];
            bs[n] = frame[off + 2];
            n += 1;
        }
    }
    for (bot_start..bh) |ry| {
        const row_off = ((by + ry) * fw + bx) * 3;
        for (0..bw) |rx| {
            const off = row_off + rx * 3;
            rs[n] = frame[off];
            gs[n] = frame[off + 1];
            bs[n] = frame[off + 2];
            n += 1;
        }
    }
    return .{ medianU8(rs[0..n]), medianU8(gs[0..n]), medianU8(bs[0..n]) };
}

fn find1DRuns(mask: []const bool, min_len: usize, max_gap: usize, out: []Run) usize {
    var count: usize = 0;
    var i: usize = 0;
    const n = mask.len;
    while (i < n) {
        if (!mask[i]) {
            i += 1;
            continue;
        }
        const s = i;
        while (i < n and mask[i]) : (i += 1) {}
        const e = i;

        if (count > 0 and (s - out[count - 1].e) <= max_gap) {
            out[count - 1].e = e;
        } else if (count < out.len) {
            out[count] = .{ .s = s, .e = e };
            count += 1;
        }
    }
    // Filter by min_len in-place
    var w_idx: usize = 0;
    for (0..count) |r_idx| {
        if (out[r_idx].e - out[r_idx].s >= min_len) {
            out[w_idx] = out[r_idx];
            w_idx += 1;
        }
    }
    return w_idx;
}

fn extractContrastAlpha(
    frame: []const u8,
    fw: usize,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    bg: [3]u8,
    alpha_out: []f32,
) void {
    const bg_y: f32 = 0.299 * @as(f32, @floatFromInt(bg[0])) +
        0.587 * @as(f32, @floatFromInt(bg[1])) +
        0.114 * @as(f32, @floatFromInt(bg[2]));
    const dark_bg = bg_y < 128.0;

    var peak: f32 = 0.0;
    for (0..bh) |ry| {
        const src_row = ((by + ry) * fw + bx) * 3;
        const dst_row = ry * bw;
        for (0..bw) |rx| {
            const off = src_row + rx * 3;
            const y: f32 = 0.299 * @as(f32, @floatFromInt(frame[off])) +
                0.587 * @as(f32, @floatFromInt(frame[off + 1])) +
                0.114 * @as(f32, @floatFromInt(frame[off + 2]));
            const signed = if (dark_bg) (y - bg_y) else (bg_y - y);
            const d = if (signed > 0.0) signed else 0.0;
            alpha_out[dst_row + rx] = d;
            if (d > peak) peak = d;
        }
    }

    if (peak < 20.0) {
        @memset(alpha_out[0 .. bh * bw], 0.0);
        return;
    }

    const inv_peak: f32 = 1.0 / peak;
    const total = bh * bw;
    var i: usize = 0;
    const Vec8 = @Vector(8, f32);
    const inv_v: Vec8 = @splat(inv_peak);
    const one_v: Vec8 = @splat(1.0);
    while (i + 8 <= total) : (i += 8) {
        var v: Vec8 = alpha_out[i..][0..8].*;
        v = @min(v * inv_v, one_v);
        alpha_out[i..][0..8].* = v;
    }
    while (i < total) : (i += 1) {
        alpha_out[i] = @min(alpha_out[i] * inv_peak, 1.0);
    }
}

// ---------------------------------------------------------------------------
// 3. Glyph Resampling, AVX2/FMA i8 Atlas Matching, Valley DP & Dot-Above-Stem
// ---------------------------------------------------------------------------

fn resampleLineVertical(
    alpha: []const f32,
    alpha_stride: usize,
    lh: usize,
    lw: usize,
    asc_top: f32,
    base_bot: f32,
    line_16_out: []f32,
) f32 {
    const asc_h = @max(base_bot - asc_top, 4.0);
    const scale = ASC_H_TARGET / asc_h;
    const inv_scale = 1.0 / scale;

    for (0..PATCH_H) |dy| {
        const src_y = asc_top + (@as(f32, @floatFromInt(dy)) - ASC_TOP_TARGET) * inv_scale;
        const y0_f = @floor(src_y);
        const y0: i32 = @intFromFloat(y0_f);
        const wy = src_y - y0_f;
        const y1: i32 = y0 + 1;

        const valid0 = (y0 >= 0) and (y0 < @as(i32, @intCast(lh)));
        const valid1 = (y1 >= 0) and (y1 < @as(i32, @intCast(lh)));
        const dst_row = dy * lw;

        if (!valid0 and !valid1) {
            @memset(line_16_out[dst_row .. dst_row + lw], 0.0);
        } else if (valid0 and valid1) {
            const r0: usize = @intCast(y0);
            const r1: usize = @intCast(y1);
            const w0 = 1.0 - wy;
            const s0 = alpha[r0 * alpha_stride ..][0..lw];
            const s1 = alpha[r1 * alpha_stride ..][0..lw];
            for (0..lw) |x| {
                line_16_out[dst_row + x] = s0[x] * w0 + s1[x] * wy;
            }
        } else if (valid0) {
            const r0: usize = @intCast(y0);
            const w0 = 1.0 - wy;
            const s0 = alpha[r0 * alpha_stride ..][0..lw];
            for (0..lw) |x| {
                line_16_out[dst_row + x] = s0[x] * w0;
            }
        } else {
            const r1: usize = @intCast(y1);
            const s1 = alpha[r1 * alpha_stride ..][0..lw];
            for (0..lw) |x| {
                line_16_out[dst_row + x] = s1[x] * wy;
            }
        }
    }
    return scale;
}

fn sampleHorizontalPatch(
    line_16: []const f32,
    lw: usize,
    x0: usize,
    x1: usize,
    scale: f32,
    patch_out: *[PATCH_DIM]f32,
) void {
    const x0_f: f32 = @floatFromInt(x0);
    const x1_f: f32 = @floatFromInt(x1);
    const gw = @max(x1_f - x0_f, 1.0);
    const scale_x = @min(scale, 11.5 / gw);
    const inv_scale_x = 1.0 / scale_x;
    const g_cx = 0.5 * (x0_f + x1_f - 1.0);

    const x0_i: i32 = @intCast(x0);
    const x1_i: i32 = @intCast(x1);
    const lw_i: i32 = @intCast(lw);

    var ix0s: [PATCH_W]i32 = undefined;
    var wxs: [PATCH_W]f32 = undefined;
    var vx0s: [PATCH_W]bool = undefined;
    var vx1s: [PATCH_W]bool = undefined;

    for (0..PATCH_W) |dx| {
        const dx_c: f32 = @as(f32, @floatFromInt(dx)) - 5.5;
        const src_x = g_cx + dx_c * inv_scale_x;
        const ix0_f = @floor(src_x);
        const ix0: i32 = @intFromFloat(ix0_f);
        const ix1: i32 = ix0 + 1;
        ix0s[dx] = ix0;
        wxs[dx] = src_x - ix0_f;
        vx0s[dx] = (ix0 >= x0_i) and (ix0 < x1_i) and (ix0 >= 0) and (ix0 < lw_i);
        vx1s[dx] = (ix1 >= x0_i) and (ix1 < x1_i) and (ix1 >= 0) and (ix1 < lw_i);
    }

    var peak: f32 = 0.0;
    for (0..PATCH_H) |dy| {
        const src_row = line_16[dy * lw ..];
        const dst_row = dy * PATCH_W;
        for (0..PATCH_W) |dx| {
            const v0: f32 = if (vx0s[dx]) src_row[@intCast(ix0s[dx])] else 0.0;
            const v1: f32 = if (vx1s[dx]) src_row[@intCast(ix0s[dx] + 1)] else 0.0;
            const val = v0 * (1.0 - wxs[dx]) + v1 * wxs[dx];
            patch_out[dst_row + dx] = val;
            if (val > peak) peak = val;
        }
    }

    if (peak > 1e-4) {
        const inv_peak = 1.0 / peak;
        for (0..PATCH_DIM) |i| {
            patch_out[i] *= inv_peak;
        }
    }
}

const MatchResult = struct {
    ch: u8,
    score: f32,
};

fn matchPatchSIMD(patch: *const [PATCH_DIM]f32, atlas: AtlasView) MatchResult {
    const Vec8 = @Vector(8, f32);
    const Vec8I8 = @Vector(8, i8);

    // 1. Compute mean
    var sum_v: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i < PATCH_DIM) : (i += 8) {
        sum_v += patch[i..][0..8].*;
    }
    const mean: f32 = @reduce(.Add, sum_v) * (1.0 / @as(f32, @floatFromInt(PATCH_DIM)));
    const mean_v: Vec8 = @splat(mean);

    // 2. Zero-mean & compute L2 norm (explicit FMA)
    var norm_vec: [PATCH_DIM]f32 align(32) = undefined;
    var sq_v: Vec8 = @splat(0.0);
    i = 0;
    while (i < PATCH_DIM) : (i += 8) {
        const centered: Vec8 = patch[i..][0..8].* - mean_v;
        norm_vec[i..][0..8].* = centered;
        sq_v = @mulAdd(Vec8, centered, centered, sq_v);
    }
    const norm_sq = @reduce(.Add, sq_v);
    const norm = @sqrt(norm_sq);
    const inv_norm: f32 = if (norm > 1e-6) (1.0 / norm) else 1.0;
    const inv_norm_v: Vec8 = @splat(inv_norm);
    i = 0;
    while (i < PATCH_DIM) : (i += 8) {
        norm_vec[i..][0..8].* = @as(Vec8, norm_vec[i..][0..8].*) * inv_norm_v;
    }

    // 3. Dot product against all i8 templates using 256-bit SIMD + FMA
    var best_score: f32 = -1e9;
    var best_idx: usize = 0;
    for (0..atlas.num_templates) |t| {
        const tmpl = atlas.templates[t * PATCH_DIM ..][0..PATCH_DIM];
        var acc0: Vec8 = @splat(0.0);
        var acc1: Vec8 = @splat(0.0);
        var k: usize = 0;
        while (k < PATCH_DIM) : (k += 16) {
            const p0: Vec8 = norm_vec[k..][0..8].*;
            const p1: Vec8 = norm_vec[k + 8 ..][0..8].*;
            const t0_i8: Vec8I8 = tmpl[k..][0..8].*;
            const t1_i8: Vec8I8 = tmpl[k + 8 ..][0..8].*;
            const t0: Vec8 = @floatFromInt(t0_i8);
            const t1: Vec8 = @floatFromInt(t1_i8);
            acc0 = @mulAdd(Vec8, p0, t0, acc0);
            acc1 = @mulAdd(Vec8, p1, t1, acc1);
        }
        const dot = @reduce(.Add, acc0 + acc1) * (1.0 / 127.0);
        if (dot > best_score) {
            best_score = dot;
            best_idx = t;
        }
    }

    return .{
        .ch = if (atlas.num_templates > 0) atlas.labels[best_idx] else '?',
        .score = best_score,
    };
}

/// Quick vertical dot-above-stem check on raw alpha_line for 'i' vs 'l'/'I'.
fn refineVerticalStemChar(
    ch: u8,
    alpha: []const f32,
    alpha_stride: usize,
    lh: usize,
    x0: usize,
    x1: usize,
    all_caps: bool,
) u8 {
    if (ch != 'i' and ch != 'l' and ch != 'I') return ch;
    if (lh < 5 or x1 <= x0) return ch;

    var row_max: [64]f32 = undefined;
    const rows = @min(lh, 64);
    var r_top: usize = rows;
    var r_bot: usize = 0;

    for (0..rows) |r| {
        var m: f32 = 0.0;
        const base = r * alpha_stride;
        for (x0..x1) |c| {
            const v = alpha[base + c];
            if (v > m) m = v;
        }
        row_max[r] = m;
        if (m > 0.25) {
            if (r < r_top) r_top = r;
            r_bot = r;
        }
    }

    if (r_top >= rows or r_bot <= r_top + 4) {
        return if (all_caps and ch == 'l') 'I' else ch;
    }

    // Check for a vertical dip (dot-gap-stem) in the upper half of the glyph
    const span_h = r_bot - r_top;
    const search_end = @min(r_bot, r_top + (span_h / 2) + 1);
    var has_dot_gap = false;

    var r = r_top + 1;
    while (r < search_end) : (r += 1) {
        var dot_peak: f32 = 0.0;
        for (r_top..r) |dr| {
            if (row_max[dr] > dot_peak) dot_peak = row_max[dr];
        }
        var stem_peak: f32 = 0.0;
        for (r + 1 .. r_bot + 1) |sr| {
            if (row_max[sr] > stem_peak) stem_peak = row_max[sr];
        }
        const min_peak = @min(dot_peak, stem_peak);
        if (min_peak > 0.35 and row_max[r] < 0.85 * min_peak) {
            has_dot_gap = true;
            break;
        }
    }

    if (has_dot_gap) {
        return 'i';
    }
    if (all_caps) {
        return 'I';
    }
    if (ch == 'i') {
        return 'l';
    }
    return ch;
}

/// Valley-restricted DP splitter for touching glyph runs.
fn dpSegmentRun(
    alpha: []const f32,
    alpha_stride: usize,
    lh: usize,
    line_16: []const f32,
    lw: usize,
    scale: f32,
    x0: usize,
    x1: usize,
    single: MatchResult,
    asc_h: f32,
    all_caps: bool,
    atlas: AtlasView,
    out_chars: []u8,
    out_len: *usize,
) void {
    const W = x1 - x0;
    if (single.score >= 0.88 or W < 5 or W > 128) {
        if (out_len.* < out_chars.len) {
            out_chars[out_len.*] = refineVerticalStemChar(single.ch, alpha, alpha_stride, lh, x0, x1, all_caps);
            out_len.* += 1;
        }
        return;
    }

    const min_w: usize = 2;
    const max_w_f = @round(1.35 * asc_h);
    const max_w: usize = @min(W, @max(@as(usize, 13), @as(usize, @intFromFloat(max_w_f))));
    const split_penalty: f32 = 0.55;

    // 1. Compute column ink sum profile for valley detection
    var col_sum: [128]f32 = undefined;
    var max_cs: f32 = 0.0;
    for (0..W) |c| {
        var s: f32 = 0.0;
        for (0..PATCH_H) |r| {
            s += line_16[r * lw + x0 + c];
        }
        col_sum[c] = s;
        if (s > max_cs) max_cs = s;
    }

    // 2. Collect valley-restricted candidate cut positions in [0..W]
    var is_cut: [129]bool = @splat(false);
    is_cut[0] = true;
    is_cut[W] = true;

    const low_thresh = 0.50 * max_cs;
    var c: usize = 2;
    while (c + 2 <= W) : (c += 1) {
        const v_l = col_sum[c - 1];
        const v_c = col_sum[c];
        const v_r = if (c + 1 < W) col_sum[c + 1] else col_sum[c];
        // Local minimum at c or c-1, or low-ink column
        const is_valley_c = (v_c <= v_l and v_c <= v_r);
        const is_valley_l = (c >= 2) and (v_l <= col_sum[c - 2] and v_l <= v_c);
        if (is_valley_c or is_valley_l or v_c <= low_thresh or v_l <= low_thresh) {
            is_cut[c] = true;
        }
    }

    // Ensure no gap between consecutive cuts exceeds max_w
    var last_cut: usize = 0;
    for (1..W + 1) |pos| {
        if (is_cut[pos]) {
            if (pos - last_cut > max_w) {
                var fill = last_cut + 3;
                while (fill < pos) : (fill += 3) {
                    is_cut[fill] = true;
                }
            }
            last_cut = pos;
        }
    }

    var cuts: [129]usize = undefined;
    var n_cuts: usize = 0;
    for (0..W + 1) |pos| {
        if (is_cut[pos]) {
            cuts[n_cuts] = pos;
            n_cuts += 1;
        }
    }

    // 3. DP over valley-restricted cuts
    const NEG_INF: f32 = -1e9;
    var dp: [129]f32 = @splat(NEG_INF);
    var back_a: [129]u8 = @splat(0);
    var back_ch: [129]u8 = @splat(0);
    var has_back: [129]bool = @splat(false);
    dp[0] = 0.0;

    // Include the unsplit single glyph as a candidate transition (0 -> W)
    const whole_val = @as(f32, @floatFromInt(W)) * single.score - split_penalty;
    dp[W] = whole_val;
    back_a[W] = 0;
    back_ch[W] = refineVerticalStemChar(single.ch, alpha, alpha_stride, lh, x0, x1, all_caps);
    has_back[W] = true;

    var patch: [PATCH_DIM]f32 align(32) = undefined;

    for (0..n_cuts) |ci| {
        const a = cuts[ci];
        if (dp[a] <= NEG_INF * 0.5) continue;
        const base_val = dp[a];

        for (ci + 1..n_cuts) |cj| {
            const b = cuts[cj];
            const span_w = b - a;
            if (span_w < min_w) continue;
            if (span_w > max_w) break;
            if (a == 0 and b == W) continue;

            sampleHorizontalPatch(line_16, lw, x0 + a, x0 + b, scale, &patch);
            const m = matchPatchSIMD(&patch, atlas);
            const val = base_val + @as(f32, @floatFromInt(span_w)) * m.score - split_penalty;
            if (val > dp[b]) {
                dp[b] = val;
                back_a[b] = @intCast(a);
                back_ch[b] = refineVerticalStemChar(m.ch, alpha, alpha_stride, lh, x0 + a, x0 + b, all_caps);
                has_back[b] = true;
            }
        }
    }

    if (!has_back[W]) {
        if (out_len.* < out_chars.len) {
            out_chars[out_len.*] = refineVerticalStemChar(single.ch, alpha, alpha_stride, lh, x0, x1, all_caps);
            out_len.* += 1;
        }
        return;
    }

    var rev_buf: [64]u8 = undefined;
    var rev_len: usize = 0;
    var cur: usize = W;
    while (cur > 0 and rev_len < rev_buf.len) {
        rev_buf[rev_len] = back_ch[cur];
        rev_len += 1;
        cur = back_a[cur];
    }

    var k = rev_len;
    while (k > 0) {
        k -= 1;
        if (out_len.* < out_chars.len) {
            out_chars[out_len.*] = rev_buf[k];
            out_len.* += 1;
        }
    }
}

fn readTextFromAlphaLine(
    alpha: []const f32,
    alpha_stride: usize,
    lh: usize,
    lw: usize,
    atlas: AtlasView,
    alloc: std.mem.Allocator,
    out_buf: []u8,
) usize {
    if (lh < 4 or lw < 2) return 0;

    const col_mask = alloc.alloc(bool, lw) catch return 0;
    const col_max = alloc.alloc(f32, lw) catch return 0;
    for (0..lw) |x| {
        var m: f32 = 0.0;
        for (0..lh) |y| {
            const v = alpha[y * alpha_stride + x];
            if (v > m) m = v;
        }
        col_max[x] = m;
        col_mask[x] = m > 0.30;
    }

    var runs_buf: [256]Run = undefined;
    var n_runs = find1DRuns(col_mask, 1, 0, &runs_buf);
    if (n_runs == 0) {
        for (0..lw) |x| {
            col_mask[x] = col_max[x] > 0.18;
        }
        n_runs = find1DRuns(col_mask, 1, 0, &runs_buf);
        if (n_runs == 0) return 0;
    }

    var g_tops: [256]usize = undefined;
    var g_bots: [256]usize = undefined;
    var n_g: usize = 0;
    var min_top: usize = lh;
    var max_top: usize = 0;
    var min_bot: usize = lh;
    var max_bot: usize = 0;

    for (0..n_runs) |ri| {
        const r = runs_buf[ri];
        var first_y: usize = lh;
        var last_y: usize = 0;
        var found = false;
        for (0..lh) |y| {
            var rm: f32 = 0.0;
            const row_off = y * alpha_stride;
            for (r.s..r.e) |x| {
                const v = alpha[row_off + x];
                if (v > rm) rm = v;
            }
            if (rm > 0.28) {
                if (!found) first_y = y;
                last_y = y;
                found = true;
            }
        }
        if (found and n_g < 256) {
            g_tops[n_g] = first_y;
            g_bots[n_g] = last_y;
            if (first_y < min_top) min_top = first_y;
            if (first_y > max_top) max_top = first_y;
            if (last_y < min_bot) min_bot = last_y;
            if (last_y > max_bot) max_bot = last_y;
            n_g += 1;
        }
    }
    if (n_g == 0) return 0;

    var asc_top: f32 = @floatFromInt(min_top);
    const base_bot: f32 = medianUsizeF32(g_bots[0..n_g]);
    var asc_h: f32 = @max(base_bot - asc_top, 5.0);

    const all_caps = (n_g >= 3) and (max_top == min_top) and (max_bot == min_bot);
    if (all_caps) {
        asc_top = asc_top - 0.11 * asc_h;
        asc_h = @max(base_bot - asc_top, 5.0);
    }

    const space_thresh: f32 = @max(3.5, 0.34 * asc_h);

    const line_16 = alloc.alloc(f32, PATCH_H * lw) catch return 0;
    const scale = resampleLineVertical(alpha, alpha_stride, lh, lw, asc_top, base_bot, line_16);

    var out_len: usize = 0;
    var prev_x1: ?usize = null;
    var patch: [PATCH_DIM]f32 align(32) = undefined;

    for (0..n_runs) |ri| {
        const r = runs_buf[ri];
        if (prev_x1) |px1| {
            if (@as(f32, @floatFromInt(r.s - px1)) >= space_thresh) {
                if (out_len < out_buf.len) {
                    out_buf[out_len] = ' ';
                    out_len += 1;
                }
            }
        }
        sampleHorizontalPatch(line_16, lw, r.s, r.e, scale, &patch);
        const m = matchPatchSIMD(&patch, atlas);
        dpSegmentRun(
            alpha,
            alpha_stride,
            lh,
            line_16,
            lw,
            scale,
            r.s,
            r.e,
            m,
            asc_h,
            all_caps,
            atlas,
            out_buf,
            &out_len,
        );
        prev_x1 = r.e;
    }

    // Trim leading/trailing spaces
    var start: usize = 0;
    while (start < out_len and out_buf[start] == ' ') : (start += 1) {}
    var end: usize = out_len;
    while (end > start and out_buf[end - 1] == ' ') : (end -= 1) {}
    const trimmed_len = end - start;
    if (start > 0 and trimmed_len > 0) {
        std.mem.copyForwards(u8, out_buf[0..trimmed_len], out_buf[start..end]);
    }
    return trimmed_len;
}

fn readElementText(
    frame: []const u8,
    fw: usize,
    bbox: BBox,
    pad_in: usize,
    atlas: AtlasView,
    alloc: std.mem.Allocator,
    out_buf: []u8,
) usize {
    const x: usize = @intCast(bbox.x);
    const y: usize = @intCast(bbox.y);
    const w: usize = @intCast(bbox.w);
    const h: usize = @intCast(bbox.h);
    if (w <= 2 * pad_in or h <= 2 * pad_in) return 0;

    const ix0 = x + pad_in;
    const iy0 = y + pad_in;
    const iw = w - 2 * pad_in;
    const ih = h - 2 * pad_in;

    const bg = borderBg(frame, fw, ix0, iy0, iw, ih, alloc);
    const alpha = alloc.alloc(f32, ih * iw) catch return 0;
    extractContrastAlpha(frame, fw, ix0, iy0, iw, ih, bg, alpha);

    var row_mask: [512]bool = undefined;
    const rows = @min(ih, 512);
    for (0..rows) |r| {
        var m: f32 = 0.0;
        const off = r * iw;
        for (0..iw) |c| {
            if (alpha[off + c] > m) m = alpha[off + c];
        }
        row_mask[r] = m > 0.20;
    }

    var row_runs: [64]Run = undefined;
    const n_rr = find1DRuns(row_mask[0..rows], 4, 2, &row_runs);
    if (n_rr == 0) return 0;

    var best_r = row_runs[0];
    for (1..n_rr) |i| {
        if ((row_runs[i].e - row_runs[i].s) > (best_r.e - best_r.s)) {
            best_r = row_runs[i];
        }
    }
    return readTextFromAlphaLine(
        alpha[best_r.s * iw ..],
        iw,
        best_r.e - best_r.s,
        iw,
        atlas,
        alloc,
        out_buf,
    );
}

// ---------------------------------------------------------------------------
// 4. Window & Region Detection + BAR / SIDE / MAIN Parsing
// ---------------------------------------------------------------------------

fn detectWindowAndRegions(frame: []const u8, fw: usize, fh: usize) struct { win: BBox, bar: BBox, side: BBox, main: BBox } {
    const bg = pxAt(frame, fw, 0, 0);

    var min_y: usize = fh;
    var max_y: usize = 0;
    var min_x: usize = fw;
    var max_x: usize = 0;
    var found = false;

    var y: usize = 0;
    while (y < fh) : (y += 4) {
        var x: usize = 0;
        while (x < fw) : (x += 4) {
            const p = pxAt(frame, fw, x, y);
            if (p[0] != bg[0] or p[1] != bg[1] or p[2] != bg[2]) {
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                found = true;
            }
        }
    }

    var wx: usize = 0;
    var wy: usize = 0;
    var ww: usize = fw;
    var wh: usize = fh;

    if (found) {
        const cy0 = if (min_y >= 4) min_y - 4 else 0;
        const cy1 = @min(fh, max_y + 4);
        const cx0 = if (min_x >= 4) min_x - 4 else 0;
        const cx1 = @min(fw, max_x + 4);

        // Top strip
        wy = cy0;
        top_loop: for (cy0..@min(fh, cy0 + 8)) |ry| {
            var rx = cx0;
            while (rx < cx1) : (rx += 8) {
                const p = pxAt(frame, fw, rx, ry);
                if (p[0] != bg[0] or p[1] != bg[1] or p[2] != bg[2]) {
                    wy = ry;
                    break :top_loop;
                }
            }
        }
        // Bottom strip
        const bot_start = if (cy1 >= 8) cy1 - 8 else 0;
        var wy_end: usize = cy1;
        var ry_b = cy1;
        bot_loop: while (ry_b > bot_start) {
            ry_b -= 1;
            var rx = cx0;
            while (rx < cx1) : (rx += 8) {
                const p = pxAt(frame, fw, rx, ry_b);
                if (p[0] != bg[0] or p[1] != bg[1] or p[2] != bg[2]) {
                    wy_end = ry_b + 1;
                    break :bot_loop;
                }
            }
        }
        // Left strip
        wx = cx0;
        left_loop: for (cx0..@min(fw, cx0 + 8)) |rx| {
            var ry = cy0;
            while (ry < cy1) : (ry += 8) {
                const p = pxAt(frame, fw, rx, ry);
                if (p[0] != bg[0] or p[1] != bg[1] or p[2] != bg[2]) {
                    wx = rx;
                    break :left_loop;
                }
            }
        }
        // Right strip
        const right_start = if (cx1 >= 8) cx1 - 8 else 0;
        var wx_end: usize = cx1;
        var rx_r = cx1;
        right_loop: while (rx_r > right_start) {
            rx_r -= 1;
            var ry = cy0;
            while (ry < cy1) : (ry += 8) {
                const p = pxAt(frame, fw, rx_r, ry);
                if (p[0] != bg[0] or p[1] != bg[1] or p[2] != bg[2]) {
                    wx_end = rx_r + 1;
                    break :right_loop;
                }
            }
        }
        ww = if (wx_end > wx) wx_end - wx else fw;
        wh = if (wy_end > wy) wy_end - wy else fh;
    }

    // Top bar height via row medians
    const top_h = @min(@as(usize, 120), wh);
    var row_med: [120][3]u8 = undefined;
    for (0..top_h) |r| {
        var rs: [128]u8 = undefined;
        var gs: [128]u8 = undefined;
        var bs: [128]u8 = undefined;
        var n: usize = 0;
        var cx: usize = 0;
        while (cx < ww and n < 128) : (cx += 16) {
            const p = pxAt(frame, fw, wx + cx, wy + r);
            rs[n] = p[0];
            gs[n] = p[1];
            bs[n] = p[2];
            n += 1;
        }
        row_med[r] = .{ medianU8(rs[0..n]), medianU8(gs[0..n]), medianU8(bs[0..n]) };
    }
    var max_rjump: u32 = 0;
    var bar_h: usize = 0;
    if (top_h >= 2) {
        for (0..top_h - 1) |r| {
            const j: u32 = @as(u32, absDiffU8(row_med[r + 1][0], row_med[r][0])) +
                @as(u32, absDiffU8(row_med[r + 1][1], row_med[r][1])) +
                @as(u32, absDiffU8(row_med[r + 1][2], row_med[r][2]));
            if (j > max_rjump) {
                max_rjump = j;
                bar_h = r + 1;
            }
        }
        if (max_rjump <= 15) bar_h = 0;
    }

    // Sidebar width via column medians across 12 body rows
    const body_y = wy + bar_h;
    const body_h = wh - bar_h;
    var sample_ys: [12]usize = undefined;
    const y_lo: f32 = @floatFromInt(body_y + 10);
    const y_hi: f32 = @floatFromInt(wy + wh - 10);
    for (0..12) |k| {
        const t = @as(f32, @floatFromInt(k)) / 11.0;
        sample_ys[k] = @intFromFloat(y_lo + t * (y_hi - y_lo));
    }

    var prev_cmed: [3]u8 = .{ 0, 0, 0 };
    var max_cjump: u32 = 0;
    var side_w: usize = 0;
    for (0..ww) |cx| {
        var rs: [12]u8 = undefined;
        var gs: [12]u8 = undefined;
        var bs: [12]u8 = undefined;
        for (0..12) |k| {
            const p = pxAt(frame, fw, wx + cx, sample_ys[k]);
            rs[k] = p[0];
            gs[k] = p[1];
            bs[k] = p[2];
        }
        const cmed: [3]u8 = .{ medianU8(&rs), medianU8(&gs), medianU8(&bs) };
        if (cx > 0) {
            const j: u32 = @as(u32, absDiffU8(cmed[0], prev_cmed[0])) +
                @as(u32, absDiffU8(cmed[1], prev_cmed[1])) +
                @as(u32, absDiffU8(cmed[2], prev_cmed[2]));
            if (j > max_cjump) {
                max_cjump = j;
                side_w = cx;
            }
        }
        prev_cmed = cmed;
    }
    if (max_cjump <= 40) side_w = 0;

    return .{
        .win = .{ .x = @intCast(wx), .y = @intCast(wy), .w = @intCast(ww), .h = @intCast(wh) },
        .bar = .{ .x = @intCast(wx), .y = @intCast(wy), .w = @intCast(ww), .h = @intCast(bar_h) },
        .side = .{ .x = @intCast(wx), .y = @intCast(body_y), .w = @intCast(side_w), .h = @intCast(body_h) },
        .main = .{ .x = @intCast(wx + side_w), .y = @intCast(body_y), .w = @intCast(ww - side_w), .h = @intCast(body_h) },
    };
}

fn pushElement(
    out_elements: []UIElementC,
    count: *usize,
    role: u8,
    region: u8,
    active: bool,
    id_str: []const u8,
    bbox: BBox,
    text: []const u8,
) void {
    if (count.* >= out_elements.len) return;
    var el: UIElementC = std.mem.zeroes(UIElementC);
    el.role = role;
    el.region = region;
    el.active = if (active) 1 else 0;
    const id_n = @min(id_str.len, el.id.len);
    @memcpy(el.id[0..id_n], id_str[0..id_n]);
    el.id_len = @intCast(id_n);
    el.bbox = bbox;
    const txt_n = @min(text.len, el.text.len);
    @memcpy(el.text[0..txt_n], text[0..txt_n]);
    el.text_len = @intCast(txt_n);
    out_elements[count.*] = el;
    count.* += 1;
}

fn parseBar(
    frame: []const u8,
    fw: usize,
    bbox: BBox,
    atlas: AtlasView,
    fba: *std.heap.FixedBufferAllocator,
    out_elements: []UIElementC,
    count: *usize,
) void {
    if (bbox.h < 8 or bbox.w <= 0) return;
    const bx: usize = @intCast(bbox.x);
    const by: usize = @intCast(bbox.y);
    const bw: usize = @intCast(bbox.w);
    const bh: usize = @intCast(bbox.h);

    const saved = fba.end_index;
    defer fba.end_index = saved;
    const alloc = fba.allocator();

    const bg = dominantBg(frame, fw, bx, by, bw, bh);
    const alpha = alloc.alloc(f32, bh * bw) catch return;
    extractContrastAlpha(frame, fw, bx, by, bw, bh, bg, alpha);

    const row_mask = alloc.alloc(bool, bh) catch return;
    for (0..bh) |r| {
        var m: f32 = 0.0;
        const off = r * bw;
        for (0..bw) |c| {
            if (alpha[off + c] > m) m = alpha[off + c];
        }
        row_mask[r] = m > 0.20;
    }

    var row_runs: [64]Run = undefined;
    const n_rr = find1DRuns(row_mask, 5, 2, &row_runs);

    const col_mask = alloc.alloc(bool, bw) catch return;
    var col_runs: [64]Run = undefined;
    var text_buf: [256]u8 = undefined;
    var id_buf: [16]u8 = undefined;
    var idx: usize = 0;

    for (0..n_rr) |ri| {
        const rr = row_runs[ri];
        const lh = rr.e - rr.s;
        for (0..bw) |c| {
            var m: f32 = 0.0;
            for (rr.s..rr.e) |r| {
                const v = alpha[r * bw + c];
                if (v > m) m = v;
            }
            col_mask[c] = m > 0.20;
        }
        const n_cr = find1DRuns(col_mask, 2, 32, &col_runs);
        for (0..n_cr) |ci| {
            const cr = col_runs[ci];
            const inner_saved = fba.end_index;
            const tlen = readTextFromAlphaLine(
                alpha[rr.s * bw + cr.s ..],
                bw,
                lh,
                cr.e - cr.s,
                atlas,
                fba.allocator(),
                &text_buf,
            );
            fba.end_index = inner_saved;
            if (tlen > 0) {
                const role: u8 = if (idx == 0) ROLE_TITLE else ROLE_META;
                const id_s = std.fmt.bufPrint(&id_buf, "BAR{d}", .{idx}) catch "BAR";
                pushElement(
                    out_elements,
                    count,
                    role,
                    REGION_BAR,
                    false,
                    id_s,
                    .{
                        .x = @intCast(bx + cr.s),
                        .y = @intCast(by + rr.s),
                        .w = @intCast(cr.e - cr.s),
                        .h = @intCast(lh),
                    },
                    text_buf[0..tlen],
                );
                idx += 1;
            }
        }
    }
}

fn parseSidebar(
    frame: []const u8,
    fw: usize,
    bbox: BBox,
    atlas: AtlasView,
    fba: *std.heap.FixedBufferAllocator,
    out_elements: []UIElementC,
    count: *usize,
) void {
    if (bbox.w < 20 or bbox.h < 10) return;
    const ins: usize = 2;
    const sx: usize = @intCast(bbox.x);
    const sy: usize = @intCast(bbox.y);
    const sw: usize = @intCast(bbox.w);
    const sh: usize = @intCast(bbox.h);
    const px = sx + ins;
    const py = sy + ins;
    const pw = sw - 2 * ins;
    const ph = sh - 2 * ins;

    const saved = fba.end_index;
    defer fba.end_index = saved;
    const alloc = fba.allocator();

    const bg = dominantBg(frame, fw, px, py, pw, ph);
    const row_mask = alloc.alloc(bool, ph) catch return;
    for (0..ph) |r| {
        const row_off = ((py + r) * fw + px) * 3;
        var hits: usize = 0;
        for (0..pw) |c| {
            if (absDiffU8(frame[row_off + c * 3 + 1], bg[1]) > 22) {
                hits += 1;
                if (hits >= 2) break;
            }
        }
        row_mask[r] = hits >= 2;
    }

    var row_runs: [64]Run = undefined;
    const n_rr = find1DRuns(row_mask, 5, 2, &row_runs);

    const col_mask = alloc.alloc(bool, pw) catch return;
    var col_runs: [64]Run = undefined;
    var text_buf: [256]u8 = undefined;
    var id_buf: [16]u8 = undefined;

    for (0..n_rr) |idx| {
        const rr = row_runs[idx];
        const band_h = rr.e - rr.s;
        for (0..pw) |c| {
            var hit = false;
            for (rr.s..rr.e) |r| {
                const p = pxAt(frame, fw, px + c, py + r);
                const d = @max(absDiffU8(p[0], bg[0]), @max(absDiffU8(p[1], bg[1]), absDiffU8(p[2], bg[2])));
                if (d > 22) {
                    hit = true;
                    break;
                }
            }
            col_mask[c] = hit;
        }

        const n_cr = find1DRuns(col_mask, 5, 24, &col_runs);
        if (n_cr == 0) continue;
        const c0 = col_runs[0].s;
        const c1 = col_runs[n_cr - 1].e;
        const span_w = c1 - c0;

        const item_bbox = BBox{
            .x = @intCast(px + c0),
            .y = @intCast(py + rr.s),
            .w = @intCast(span_w),
            .h = @intCast(band_h),
        };

        var is_active = false;
        if (band_h >= 24 and @as(f32, @floatFromInt(span_w)) >= @as(f32, @floatFromInt(sw)) * 0.55) {
            if (band_h > 6 and span_w > 8) {
                const inner_bg = dominantBg(frame, fw, px + c0 + 4, py + rr.s + 3, span_w - 8, band_h - 6);
                const max_d = @max(
                    absDiffU8(inner_bg[0], bg[0]),
                    @max(absDiffU8(inner_bg[1], bg[1]), absDiffU8(inner_bg[2], bg[2])),
                );
                if (max_d > 35) is_active = true;
            }
        }

        const inner_saved = fba.end_index;
        var tlen: usize = 0;
        if (is_active) {
            tlen = readElementText(frame, fw, item_bbox, 4, atlas, fba.allocator(), &text_buf);
        } else {
            const alpha = fba.allocator().alloc(f32, band_h * span_w) catch continue;
            extractContrastAlpha(frame, fw, px + c0, py + rr.s, span_w, band_h, bg, alpha);
            tlen = readTextFromAlphaLine(alpha, span_w, band_h, span_w, atlas, fba.allocator(), &text_buf);
        }
        fba.end_index = inner_saved;

        if (tlen > 0) {
            const id_s = std.fmt.bufPrint(&id_buf, "NAV{d}", .{idx}) catch "NAV";
            pushElement(out_elements, count, ROLE_NAV, REGION_SIDE, is_active, id_s, item_bbox, text_buf[0..tlen]);
        }
    }
}

fn parseMain(
    frame: []const u8,
    fw: usize,
    bbox: BBox,
    atlas: AtlasView,
    fba: *std.heap.FixedBufferAllocator,
    out_elements: []UIElementC,
    count: *usize,
) void {
    if (bbox.w < 40 or bbox.h < 10) return;
    const ins: usize = 3;
    const mx: usize = @intCast(bbox.x);
    const my: usize = @intCast(bbox.y);
    const mw: usize = @intCast(bbox.w);
    const mh: usize = @intCast(bbox.h);
    const px = mx + ins;
    const py = my + ins;
    const pw = mw - 2 * ins;
    const ph = mh - 2 * ins;

    const saved = fba.end_index;
    defer fba.end_index = saved;
    const alloc = fba.allocator();

    const bg = dominantBg(frame, fw, px, py, pw, ph);
    const row_mask = alloc.alloc(bool, ph) catch return;
    for (0..ph) |r| {
        const row_off = ((py + r) * fw + px) * 3;
        var hits: usize = 0;
        for (0..pw) |c| {
            if (absDiffU8(frame[row_off + c * 3 + 1], bg[1]) > 18) {
                hits += 1;
                if (hits >= 2) break;
            }
        }
        row_mask[r] = hits >= 2;
    }

    var row_runs: [64]Run = undefined;
    const n_rr = find1DRuns(row_mask, 5, 2, &row_runs);

    const col_mask = alloc.alloc(bool, pw) catch return;
    var col_runs: [64]Run = undefined;
    var text_buf: [256]u8 = undefined;
    var id_buf: [16]u8 = undefined;

    var btn_idx: usize = 0;
    var inp_idx: usize = 0;
    var txt_idx: usize = 0;

    for (0..n_rr) |ri| {
        const rr = row_runs[ri];
        const band_h = rr.e - rr.s;

        for (0..pw) |c| {
            var hit = false;
            for (rr.s..rr.e) |r| {
                const p = pxAt(frame, fw, px + c, py + r);
                const d = @max(absDiffU8(p[0], bg[0]), @max(absDiffU8(p[1], bg[1]), absDiffU8(p[2], bg[2])));
                if (d > 18) {
                    hit = true;
                    break;
                }
            }
            col_mask[c] = hit;
        }

        if (band_h >= 30) {
            const n_cr = find1DRuns(col_mask, 20, 2, &col_runs);
            for (0..n_cr) |ci| {
                const cr = col_runs[ci];
                const w = cr.e - cr.s;
                const wbbox = BBox{
                    .x = @intCast(px + cr.s),
                    .y = @intCast(py + rr.s),
                    .w = @intCast(w),
                    .h = @intCast(band_h),
                };

                var is_input = false;
                if (w >= 220 and w > 12 and band_h > 8) {
                    const inner_bg = dominantBg(frame, fw, px + cr.s + 6, py + rr.s + 4, w - 12, band_h - 8);
                    const mean_rgb = (@as(f32, @floatFromInt(inner_bg[0])) +
                        @as(f32, @floatFromInt(inner_bg[1])) +
                        @as(f32, @floatFromInt(inner_bg[2]))) / 3.0;
                    if (mean_rgb > 245.0) is_input = true;
                }

                const inner_saved = fba.end_index;
                const tlen = readElementText(frame, fw, wbbox, 4, atlas, fba.allocator(), &text_buf);
                fba.end_index = inner_saved;

                if (is_input) {
                    const id_s = std.fmt.bufPrint(&id_buf, "INP{d}", .{inp_idx}) catch "INP";
                    pushElement(out_elements, count, ROLE_INP, REGION_MAIN, false, id_s, wbbox, text_buf[0..tlen]);
                    inp_idx += 1;
                } else {
                    const id_s = std.fmt.bufPrint(&id_buf, "BTN{d}", .{btn_idx}) catch "BTN";
                    pushElement(out_elements, count, ROLE_BTN, REGION_MAIN, false, id_s, wbbox, text_buf[0..tlen]);
                    btn_idx += 1;
                }
            }
        } else {
            const n_cr = find1DRuns(col_mask, 2, 24, &col_runs);
            if (n_cr == 0) continue;
            const c0 = col_runs[0].s;
            const c1 = col_runs[n_cr - 1].e;
            const span_w = c1 - c0;

            const inner_saved = fba.end_index;
            const alpha = fba.allocator().alloc(f32, band_h * span_w) catch continue;
            extractContrastAlpha(frame, fw, px + c0, py + rr.s, span_w, band_h, bg, alpha);
            const tlen = readTextFromAlphaLine(alpha, span_w, band_h, span_w, atlas, fba.allocator(), &text_buf);
            fba.end_index = inner_saved;

            if (tlen > 0) {
                const role: u8 = if (band_h >= 15) ROLE_H1 else ROLE_TXT;
                const id_s = if (role == ROLE_H1 and txt_idx == 0)
                    "H1"
                else
                    (std.fmt.bufPrint(&id_buf, "TXT{d}", .{txt_idx}) catch "TXT");
                pushElement(
                    out_elements,
                    count,
                    role,
                    REGION_MAIN,
                    false,
                    id_s,
                    .{
                        .x = @intCast(px + c0),
                        .y = @intCast(py + rr.s),
                        .w = @intCast(span_w),
                        .h = @intCast(band_h),
                    },
                    text_buf[0..tlen],
                );
                txt_idx += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Exported Full-Frame & Region Parsers (C ABI)
// ---------------------------------------------------------------------------

export fn parse_and_read_frame(
    frame_rgb: [*]const u8,
    width: i32,
    height: i32,
    atlas_i8: [*]const i8,
    atlas_labels: [*]const u8,
    num_templates: i32,
    out_elements: [*]UIElementC,
    max_elements: i32,
) callconv(.c) ParseFrameResult {
    var empty = ParseFrameResult{
        .window_bbox = .{ .x = 0, .y = 0, .w = 0, .h = 0 },
        .bar_bbox = .{ .x = 0, .y = 0, .w = 0, .h = 0 },
        .side_bbox = .{ .x = 0, .y = 0, .w = 0, .h = 0 },
        .main_bbox = .{ .x = 0, .y = 0, .w = 0, .h = 0 },
        .num_elements = 0,
    };
    if (width <= 0 or height <= 0 or num_templates <= 0 or max_elements <= 0) return empty;

    const fw: usize = @intCast(width);
    const fh: usize = @intCast(height);
    const nt: usize = @intCast(num_templates);
    const max_el: usize = @intCast(max_elements);

    const frame = frame_rgb[0 .. fh * fw * 3];
    const atlas = AtlasView{
        .templates = atlas_i8[0 .. nt * PATCH_DIM],
        .labels = atlas_labels[0..nt],
        .num_templates = nt,
    };
    const out_slice = out_elements[0..max_el];

    var fba = std.heap.FixedBufferAllocator.init(&scratch_backing);

    const regs = detectWindowAndRegions(frame, fw, fh);
    var count: usize = 0;

    parseBar(frame, fw, regs.bar, atlas, &fba, out_slice, &count);
    parseSidebar(frame, fw, regs.side, atlas, &fba, out_slice, &count);
    parseMain(frame, fw, regs.main, atlas, &fba, out_slice, &count);

    empty.window_bbox = regs.win;
    empty.bar_bbox = regs.bar;
    empty.side_bbox = regs.side;
    empty.main_bbox = regs.main;
    empty.num_elements = @intCast(count);
    return empty;
}

export fn parse_and_read_region(
    frame_rgb: [*]const u8,
    width: i32,
    height: i32,
    el_bbox: BBox,
    region_bbox: BBox,
    use_element_bg: u8,
    pad_in: i32,
    atlas_i8: [*]const i8,
    atlas_labels: [*]const u8,
    num_templates: i32,
    out_text: [*]u8,
    max_text_len: i32,
) callconv(.c) i32 {
    if (width <= 0 or height <= 0 or num_templates <= 0 or max_text_len <= 0) return 0;
    if (el_bbox.w <= 0 or el_bbox.h <= 0) return 0;

    const fw: usize = @intCast(width);
    const fh: usize = @intCast(height);
    const nt: usize = @intCast(num_templates);
    const max_t: usize = @intCast(max_text_len);

    const frame = frame_rgb[0 .. fh * fw * 3];
    const atlas = AtlasView{
        .templates = atlas_i8[0 .. nt * PATCH_DIM],
        .labels = atlas_labels[0..nt],
        .num_templates = nt,
    };

    var fba = std.heap.FixedBufferAllocator.init(&scratch_backing);
    const out_slice = out_text[0..max_t];

    if (use_element_bg != 0) {
        const pad: usize = if (pad_in > 0) @intCast(pad_in) else 0;
        return @intCast(readElementText(frame, fw, el_bbox, pad, atlas, fba.allocator(), out_slice));
    } else {
        const rx: usize = @intCast(region_bbox.x);
        const ry: usize = @intCast(region_bbox.y);
        const rw: usize = @intCast(region_bbox.w);
        const rh: usize = @intCast(region_bbox.h);
        const ex: usize = @intCast(el_bbox.x);
        const ey: usize = @intCast(el_bbox.y);
        const ew: usize = @intCast(el_bbox.w);
        const eh: usize = @intCast(el_bbox.h);

        const bg = dominantBg(frame, fw, rx, ry, rw, rh);
        const alpha = fba.allocator().alloc(f32, eh * ew) catch return 0;
        extractContrastAlpha(frame, fw, ex, ey, ew, eh, bg, alpha);
        return @intCast(readTextFromAlphaLine(alpha, ew, eh, ew, atlas, fba.allocator(), out_slice));
    }
}

// ---------------------------------------------------------------------------
// 6. Zig Unit Tests (run via `zig test fb_exp/ui_core.zig`)
// ---------------------------------------------------------------------------

test "tile_diff_16x16 detects exact dirty tile and bbox" {
    const W: usize = 64;
    const H: usize = 32;
    var f0: [H * W * 3]u8 = @splat(10);
    var f1: [H * W * 3]u8 = @splat(10);

    // Zero diff initially
    const res0 = tile_diff_16x16(&f0, &f1, W, H, null, null, 0);
    try std.testing.expectEqual(@as(i32, 0), res0.num_dirty);

    // Mutate one pixel in tile (tx=2, ty=1) => pixel (35, 20)
    f1[(20 * W + 35) * 3 + 1] = 200;
    var mask: [8]u8 = @splat(0);
    var tiles: [8]u32 = @splat(0);
    const res1 = tile_diff_16x16(&f0, &f1, W, H, &mask, &tiles, 8);
    try std.testing.expectEqual(@as(i32, 1), res1.num_dirty);
    try std.testing.expectEqual(@as(i32, 32), res1.dx0);
    try std.testing.expectEqual(@as(i32, 16), res1.dy0);
    try std.testing.expectEqual(@as(i32, 48), res1.dx1);
    try std.testing.expectEqual(@as(i32, 32), res1.dy1);
    try std.testing.expectEqual(@as(u8, 1), mask[1 * 4 + 2]);
    try std.testing.expectEqual(@as(u32, 6), tiles[0]);
}

test "refineVerticalStemChar distinguishes i vs l and all-caps I" {
    // 11x3 profile mimicking bold 'i' (dot at r0..1, valley at r2, stem at r3..10)
    const i_alpha = [_]f32{
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        0.7, 0.7, 0.2,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        1.0, 1.0, 0.5,
        0.8, 0.8, 0.2,
    };
    try std.testing.expectEqual(@as(u8, 'i'), refineVerticalStemChar('l', &i_alpha, 3, 11, 0, 3, false));

    // Uniform 8x2 stem in all-caps -> 'I'
    const cap_i: [16]f32 = @splat(1.0);
    try std.testing.expectEqual(@as(u8, 'I'), refineVerticalStemChar('l', &cap_i, 2, 8, 0, 2, true));
}
