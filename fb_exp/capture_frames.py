#!/usr/bin/env python3
"""Capture Frame 0 and Frame 1 from a headless GTK3 window rendered on Xvfb."""

import os
import struct
import subprocess
import sys
import time
import numpy as np
from PIL import Image

FB_DIR = "/tmp/xvfb_fb"
FB_PATH = os.path.join(FB_DIR, "Xvfb_screen0")
OUT_DIR = "fb_exp"


def read_xwd_rgb(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    # XWDFileHeader (big-endian uint32 fields)
    header_size = struct.unpack(">I", raw[0:4])[0]
    width = struct.unpack(">I", raw[16:20])[0]
    height = struct.unpack(">I", raw[20:24])[0]
    bpp = struct.unpack(">I", raw[44:48])[0]
    bytes_per_line = struct.unpack(">I", raw[48:52])[0]
    ncolors = struct.unpack(">I", raw[76:80])[0]
    offset = header_size + ncolors * 12

    buf = np.frombuffer(raw, dtype=np.uint8, offset=offset)
    if bpp == 32:
        arr = buf[: height * bytes_per_line].reshape(height, bytes_per_line // 4, 4)
        arr = arr[:, :width, :]
        # Xvfb 24-bit in 32bpp is BGRX on little-endian
        rgb = np.ascontiguousarray(arr[:, :, [2, 1, 0]])
    elif bpp == 24:
        arr = buf[: height * bytes_per_line].reshape(height, bytes_per_line)
        arr = arr[:, : width * 3].reshape(height, width, 3)
        rgb = np.ascontiguousarray(arr[:, :, [2, 1, 0]])
    else:
        raise RuntimeError(f"Unsupported bpp: {bpp}")
    return rgb


GTK_WORKER_CODE = r"""
import os
import sys
import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, Gdk, GLib

CSS = b'''
* {
    font-family: "DejaVu Sans";
    font-size: 13px;
}
window {
    background-color: #f4f6f9;
}
.titlebar-box {
    background-color: #111827;
    padding: 0 16px;
}
.titlebar-title {
    color: #f9fafb;
    font-weight: bold;
    font-size: 14px;
}
.titlebar-meta {
    color: #9ca3af;
    font-size: 12px;
}
.sidebar {
    background-color: #1f2937;
    padding: 20px 14px;
}
.nav-header {
    color: #9ca3af;
    font-weight: bold;
    font-size: 11px;
    padding: 6px 12px 10px 12px;
}
.nav-item {
    color: #e5e7eb;
    font-size: 13px;
    padding: 10px 12px;
    border-radius: 6px;
    margin-bottom: 4px;
}
.nav-item-active {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: bold;
    font-size: 13px;
    padding: 10px 12px;
    border-radius: 6px;
    margin-bottom: 4px;
}
.main-pane {
    background-color: #f8fafc;
    padding: 28px 34px;
}
.main-heading {
    color: #0f172a;
    font-weight: bold;
    font-size: 18px;
    margin-bottom: 10px;
}
.body-text {
    color: #334155;
    font-size: 13px;
    margin-bottom: 18px;
}
.section-label {
    color: #0f172a;
    font-weight: bold;
    font-size: 14px;
    margin-bottom: 8px;
}
entry.target-entry {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 12px;
    font-size: 13px;
    min-height: 22px;
}
button.btn-primary {
    background-image: none;
    background-color: #2563eb;
    color: #ffffff;
    font-weight: bold;
    font-size: 13px;
    border: 1px solid #1d4ed8;
    border-radius: 6px;
    padding: 10px 22px;
    min-width: 110px;
    min-height: 24px;
}
button.btn-secondary {
    background-image: none;
    background-color: #e2e8f0;
    color: #0f172a;
    font-weight: bold;
    font-size: 13px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 22px;
    min-width: 100px;
    min-height: 24px;
}
'''

class AppWindow(Gtk.Window):
    def __init__(self, ready0_path, trigger1_path, ready1_path):
        super().__init__(title="Deployment Console")
        self.ready0_path = ready0_path
        self.trigger1_path = trigger1_path
        self.ready1_path = ready1_path

        self.set_decorated(False)
        self.set_default_size(1040, 620)
        self.set_size_request(1040, 620)
        self.move(120, 50)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.add(root)

        # Dark Title Bar (46px high)
        titlebar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        titlebar.get_style_context().add_class("titlebar-box")
        titlebar.set_size_request(1040, 46)
        lbl_title = Gtk.Label(label="Deployment Console")
        lbl_title.get_style_context().add_class("titlebar-title")
        lbl_title.set_xalign(0.0)
        lbl_meta = Gtk.Label(label="Cluster: prod-eu-1")
        lbl_meta.get_style_context().add_class("titlebar-meta")
        lbl_meta.set_xalign(1.0)
        titlebar.pack_start(lbl_title, False, False, 0)
        titlebar.pack_end(lbl_meta, False, False, 0)
        root.pack_start(titlebar, False, False, 0)

        # Body: Sidebar + Main Pane
        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        root.pack_start(body, True, True, 0)

        # Dark Sidebar (220px wide)
        sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        sidebar.get_style_context().add_class("sidebar")
        sidebar.set_size_request(220, 574)

        nav_hdr = Gtk.Label(label="NAVIGATION")
        nav_hdr.set_xalign(0.0)
        nav_hdr.get_style_context().add_class("nav-header")
        sidebar.pack_start(nav_hdr, False, False, 0)

        for item in ["Dashboard", "Deployments", "Analytics", "Settings"]:
            lbl = Gtk.Label(label=item)
            lbl.set_xalign(0.0)
            cls = "nav-item-active" if item == "Deployments" else "nav-item"
            lbl.get_style_context().add_class(cls)
            sidebar.pack_start(lbl, False, False, 0)

        body.pack_start(sidebar, False, False, 0)

        # Light Main Pane (820px wide)
        main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        main.get_style_context().add_class("main-pane")
        main.set_size_request(820, 574)

        h1 = Gtk.Label(label="Deployment Target Configuration")
        h1.set_xalign(0.0)
        h1.get_style_context().add_class("main-heading")
        main.pack_start(h1, False, False, 0)

        desc = Gtk.Label(label="Configure target cluster endpoint and rollout policy before release.")
        desc.set_xalign(0.0)
        desc.get_style_context().add_class("body-text")
        main.pack_start(desc, False, False, 0)

        sec = Gtk.Label(label="Settings")
        sec.set_xalign(0.0)
        sec.get_style_context().add_class("section-label")
        main.pack_start(sec, False, False, 0)

        entry_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        entry_box.set_margin_bottom(22)
        entry = Gtk.Entry()
        entry.set_text("prod-us-east-1.internal")
        entry.set_size_request(460, 42)
        entry.set_can_focus(False)
        entry.get_style_context().add_class("target-entry")
        entry_box.pack_start(entry, False, False, 0)
        main.pack_start(entry_box, False, False, 0)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        self.btn_submit = Gtk.Button(label="Submit")
        self.btn_submit.set_can_focus(False)
        self.btn_submit.get_style_context().add_class("btn-primary")
        self.btn_submit.set_size_request(140, 46)

        btn_cancel = Gtk.Button(label="Cancel")
        btn_cancel.set_can_focus(False)
        btn_cancel.get_style_context().add_class("btn-secondary")
        btn_cancel.set_size_request(120, 46)

        btn_settings = Gtk.Button(label="Settings")
        btn_settings.set_can_focus(False)
        btn_settings.get_style_context().add_class("btn-secondary")
        btn_settings.set_size_request(120, 46)

        btn_row.pack_start(self.btn_submit, False, False, 0)
        btn_row.pack_start(btn_cancel, False, False, 0)
        btn_row.pack_start(btn_settings, False, False, 0)
        main.pack_start(btn_row, False, False, 0)

        body.pack_start(main, True, True, 0)

        self.show_all()
        self.move(120, 50)
        GLib.timeout_add(500, self._signal_ready0)

    def _signal_ready0(self):
        with open(self.ready0_path, "w") as f:
            f.write("ready0")
        GLib.timeout_add(50, self._poll_trigger1)
        return False

    def _poll_trigger1(self):
        if os.path.exists(self.trigger1_path):
            self.btn_submit.set_label("Submitted")
            GLib.timeout_add(300, self._signal_ready1)
            return False
        return True

    def _signal_ready1(self):
        with open(self.ready1_path, "w") as f:
            f.write("ready1")
        GLib.timeout_add(800, Gtk.main_quit)
        return False

if __name__ == "__main__":
    win = AppWindow(sys.argv[1], sys.argv[2], sys.argv[3])
    Gtk.main()
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    f0_path = os.path.join(OUT_DIR, "frame0.npy")
    f1_path = os.path.join(OUT_DIR, "frame1.npy")
    if os.path.exists(f0_path) and os.path.exists(f1_path):
        print("Frames already exist.")
        return

    os.makedirs(FB_DIR, exist_ok=True)
    for p in ["/tmp/gtk_r0", "/tmp/gtk_t1", "/tmp/gtk_r1", "/tmp/gtk_worker.py"]:
        if os.path.exists(p):
            os.remove(p)

    with open("/tmp/gtk_worker.py", "w") as f:
        f.write(GTK_WORKER_CODE)

    xvfb = subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1280x720x24", "-fbdir", FB_DIR, "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for Xvfb framebuffer file
        for _ in range(50):
            if os.path.exists(FB_PATH) and os.path.getsize(FB_PATH) > 1280 * 720 * 3:
                break
            time.sleep(0.1)

        env = os.environ.copy()
        env["DISPLAY"] = ":99"
        env["GTK_THEME"] = "Adwaita"
        env["NO_AT_BRIDGE"] = "1"
        worker = subprocess.Popen(
            [sys.executable, "/tmp/gtk_worker.py", "/tmp/gtk_r0", "/tmp/gtk_t1", "/tmp/gtk_r1"],
            env=env,
        )

        # Wait for Frame 0
        for _ in range(100):
            if os.path.exists("/tmp/gtk_r0"):
                break
            time.sleep(0.05)
        time.sleep(0.15)
        frame0 = read_xwd_rgb(FB_PATH)
        np.save(f0_path, frame0)
        Image.fromarray(frame0).save(os.path.join(OUT_DIR, "frame0.png"))

        # Trigger Frame 1 mutation (Submit -> Submitted)
        with open("/tmp/gtk_t1", "w") as f:
            f.write("go")
        for _ in range(100):
            if os.path.exists("/tmp/gtk_r1"):
                break
            time.sleep(0.05)
        time.sleep(0.15)
        frame1 = read_xwd_rgb(FB_PATH)
        np.save(f1_path, frame1)
        Image.fromarray(frame1).save(os.path.join(OUT_DIR, "frame1.png"))

        worker.wait(timeout=5)
        diff_px = int(np.any(frame0 != frame1, axis=2).sum())
        print(f"Captured frame0 {frame0.shape} and frame1 {frame1.shape}; changed pixels={diff_px}")
    finally:
        xvfb.terminate()
        try:
            xvfb.wait(timeout=3)
        except subprocess.TimeoutExpired:
            xvfb.kill()
        for p in ["/tmp/gtk_r0", "/tmp/gtk_t1", "/tmp/gtk_r1", "/tmp/gtk_worker.py"]:
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
