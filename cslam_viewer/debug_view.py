"""Per-frame debug tiles for runs with a manifest "debug" block: stacked time plots with a needle at the
current frame, and the render / ground truth / error images of the current frame.

Both tiles are viser panels (movable, dockable windows). Updates are throttled so playback stays smooth:
the plots are re-sent at most PLOT_HZ times per second and the images at most IMAGE_HZ times per second;
the last requested frame is always shown once playback pauses.
"""

import threading
import time

import imageio.v3 as iio
import numpy as np
import plotly.graph_objects as go
import viser
from PIL import Image, ImageDraw, ImageFont
from plotly.subplots import make_subplots

from .runs import DebugData

PLOT_HZ = 4.0
IMAGE_HZ = 10.0
PANEL_WIDTH = 560
PLOT_HEIGHT = 640     # px; five stacked rows
CELL_W, CELL_H = 320, 240  # each image in the 2x2 grid
NEEDLE_COLOR = "#d62728"
TRAIN_COLOR, TEST_COLOR = "#1f77b4", "#ff7f0e"

# (y-axis title, [(frames key, legend name, color, scale)])
ROWS = [
    ("PSNR dB", None),  # filled in specially: train and test
    ("turn °/s", [("turn_rate_dps", "turn rate", "#444444", 1.0)]),
    ("brightness", [("brightness", "mean brightness", "#8c564b", 1.0)]),
    ("moving %", [("person", "people", "#d62728", 100.0), ("vehicle", "vehicles", "#9467bd", 100.0),
                  ("bike", "bikes", "#17becf", 100.0)]),
    ("sky %", [("no_depth", "no depth", "#7f7f7f", 100.0), ("sky", "sky (segmentation)", "#1f77b4", 100.0)]),
]


class DebugView:
    def __init__(self, server: viser.ViserServer, data: DebugData, title: str):
        self.server, self.data = server, data
        self.index = -1                     # requested frame
        self._image_index = self._needle_index = -1  # frames currently shown
        self._last_plot = self._last_image = 0.0
        self._lock = threading.Lock()
        f = data.frames
        self.time = np.asarray(f["time_s"], float)
        self.figure = self._build_figure()

        gui = server.gui
        self.plot_panel = gui.add_panel()
        with self.plot_panel.add_tab("Plots", icon=viser.Icon.CHART_LINE):
            gui.add_markdown(f"**{title}**: PSNR per image and possible causes. "
                             "The red needle marks the current frame.")
            self.plot = gui.add_plotly(self.figure, aspect=(PANEL_WIDTH - 40) / PLOT_HEIGHT)
        self.image_panel = gui.add_panel()
        with self.image_panel.add_tab("Images", icon=viser.Icon.PHOTO):
            self.info = gui.add_markdown("")
            self.legend = self._error_legend()
            self.grid = gui.add_image(self._compose({}), format="jpeg", jpeg_quality=85)
            gui.add_markdown("Top: render | ground truth. Bottom: error |render − gt| (mean over RGB) | its color scale.")
        try:
            server.gui.main_panel.dock_left()
            self.plot_panel.dock_right()
            self.plot_panel.set_width(PANEL_WIDTH)
            self.image_panel.dock_below(self.plot_panel)
        except Exception:  # noqa: BLE001 - placement is cosmetic; older clients keep the default layout
            pass

    def remove(self) -> None:
        self.plot_panel.remove()
        self.image_panel.remove()

    # Frame updates ----------------------------------------------------------------------------

    def set_frame(self, index: int) -> None:
        """Request a frame; shown now if the throttle allows, otherwise by a later flush()."""
        self.index = int(np.clip(index, 0, self.data.count - 1))
        self.flush()

    def flush(self) -> None:
        """Called often (the viewer's playback loop); sends what the throttle allows. Images and the
        plot needle are throttled separately, so the needle may trail the images by a fraction of a second."""
        with self._lock:
            target, now = self.index, time.perf_counter()
            if target < 0:
                return
            show_images = target != self._image_index and now - self._last_image >= 1.0 / IMAGE_HZ
            move_needle = target != self._needle_index and now - self._last_plot >= 1.0 / PLOT_HZ
            if show_images:
                self._last_image, self._image_index = now, target
            if move_needle:
                self._last_plot, self._needle_index = now, target
        if show_images:
            self._show_images(target)
        if move_needle:
            self._move_needle(target)

    def _compose(self, images: dict) -> np.ndarray:
        """2x2 grid: render | gt over error | color legend. Missing images stay dark grey."""
        grid = np.full((2 * CELL_H, 2 * CELL_W, 3), 40, np.uint8)
        for kind, (r, c) in (("render", (0, 0)), ("gt", (0, 1)), ("error", (1, 0))):
            if kind in images:
                img = Image.fromarray(images[kind][..., :3]).resize((CELL_W, CELL_H), Image.BILINEAR)
                grid[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = np.asarray(img)
        grid[CELL_H:, CELL_W:] = self.legend if hasattr(self, "legend") else 40
        return grid

    def _error_legend(self) -> np.ndarray:
        """Color bar of the error maps (the export's colorbar PNG, so the colors match exactly),
        labelled 0 and error_max."""
        img = Image.new("RGB", (CELL_W, CELL_H), (40, 40, 40))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=15)
        except TypeError:  # Pillow < 10.1 has no sized default font
            font = ImageFont.load_default()
        path = self.data.colorbar_path
        if path is not None and path.exists():
            bar = Image.open(path).convert("RGB").resize((CELL_W - 40, 40), Image.BILINEAR)
            img.paste(bar, (20, CELL_H // 2 - 20))
            draw.text((20, CELL_H // 2 + 28), "0", fill=(230, 230, 230), font=font)
            draw.text((CELL_W - 75, CELL_H // 2 + 28), f">= {self.data.error_max:g}", fill=(230, 230, 230), font=font)
        draw.text((20, CELL_H // 2 - 50), f"error per pixel ({self.data.error_colormap})", fill=(230, 230, 230),
                  font=font)
        return np.asarray(img)

    def _show_images(self, i: int) -> None:
        images = {}
        for kind in ("render", "gt", "error"):
            try:
                images[kind] = iio.imread(self.data.image_path(kind, i))
            except (FileNotFoundError, OSError, KeyError):
                pass
        self.grid.image = self._compose(images)
        f = self.data.frames
        split = "test (held out)" if bool(f["is_test"][i]) else "train"
        lines = [f"**Frame {i + 1} / {self.data.count}** · t = {self.time[i]:.1f} s · **{split}**",
                 f"PSNR {f['psnr'][i]:.2f} dB · SSIM {f['ssim'][i]:.3f} · LPIPS {f['lpips'][i]:.3f}"]
        extra = []
        if "turn_rate_dps" in f:
            extra.append(f"turn {f['turn_rate_dps'][i]:.1f} °/s")
        if "pose_err_px" in f:
            extra.append(f"timing error ≈ {f['pose_err_px'][i]:.1f} px")
        if "brightness" in f:
            extra.append(f"brightness {f['brightness'][i]:.0f}")
        if extra:
            lines.append(" · ".join(extra))
        self.info.content = "  \n".join(lines)

    def _move_needle(self, i: int) -> None:
        x = float(self.time[i])
        self.figure.layout.shapes[0].update(x0=x, x1=x)
        self.plot.figure = self.figure

    # Figure -----------------------------------------------------------------------------------

    def _build_figure(self) -> go.Figure:
        f, t = self.data.frames, self.time
        rows = [r for r in ROWS if r[1] is None or any(k in f for k, *_ in r[1])]
        fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.025)
        for row, (_, series) in enumerate(rows, start=1):
            if series is None:
                test = np.asarray(f["is_test"], bool)
                fig.add_trace(go.Scattergl(x=t[~test], y=f["psnr"][~test], name="train", mode="lines",
                                           line=dict(color=TRAIN_COLOR, width=1)), row=row, col=1)
                fig.add_trace(go.Scattergl(x=t[test], y=f["psnr"][test], name="test", mode="markers",
                                           marker=dict(color=TEST_COLOR, size=4)), row=row, col=1)
                continue
            for key, name, color, scale in series:
                if key in f:
                    fig.add_trace(go.Scattergl(x=t, y=np.asarray(f[key], float) * scale, name=name, mode="lines",
                                               line=dict(color=color, width=1)), row=row, col=1)
        fig.add_shape(type="line", xref="x", yref="paper", x0=t[0], x1=t[0], y0=0, y1=1,
                      line=dict(color=NEEDLE_COLOR, width=1.5))
        for row, (title, _) in enumerate(rows, start=1):
            fig.update_yaxes(title_text=title, title_standoff=4, row=row, col=1)
        fig.update_xaxes(title_text="time (s)", row=len(rows), col=1)
        fig.update_layout(margin=dict(l=55, r=10, t=10, b=40), height=PLOT_HEIGHT, autosize=True,
                          template="plotly_white", legend=dict(orientation="h", y=-0.1, font=dict(size=10)),
                          font=dict(size=10), uirevision="keep", hovermode="x unified")
        return fig
