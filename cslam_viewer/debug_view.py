"""Per-frame debug tiles for runs with a manifest "debug" block: stacked time plots with a needle at the
current frame, and the render / ground truth / color error / depth error images of the current frame.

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
from PIL import Image, ImageDraw
from plotly.subplots import make_subplots

from .legend import BG, FG, font, legend_image
from .runs import DebugData

PLOT_HZ = 4.0
IMAGE_HZ = 10.0
PANEL_WIDTH = 560
ROW_HEIGHT = 78       # px per stacked plot row
CELL_W, CELL_H = 320, 240  # each image in the grid
LEGEND_H = 120             # legend row under the error images
NEEDLE_COLOR = "#d62728"
TRAIN_COLOR, TEST_COLOR = "#1f77b4", "#ff7f0e"

# (y-axis title, [(frames key, legend name, color, scale)])
ROWS = [
    ("PSNR dB", None),  # filled in specially: train and test
    ("turn °/s", [("turn_rate_dps", "turn rate", "#444444", 1.0)]),
    ("speed m/s", [("speed_mps", "speed", "#2ca02c", 1.0)]),
    ("sharpness", [("sharpness", "sharpness (Laplacian var.)", "#e377c2", 1.0)]),
    ("brightness", [("brightness", "mean brightness", "#8c564b", 1.0)]),
    ("moving %", [("person", "people", "#d62728", 100.0), ("vehicle", "vehicles", "#9467bd", 100.0),
                  ("bike", "bikes", "#17becf", 100.0)]),
    ("sky %", [("no_depth", "no depth", "#7f7f7f", 100.0), ("sky", "sky (segmentation)", "#1f77b4", 100.0)]),
    ("depth err m", [("depth_err_med", "median |render - sensor depth|", "#bcbd22", 1.0)]),
    ("floaters %", [("floater_frac", "render in front of sensor depth", "#d62728", 100.0)]),
]
# Image grid: (kind, row, col); legends of the two error kinds go in the row below them.
GRID = (("render", 0, 0), ("gt", 0, 1), ("error", 1, 0), ("depth_error", 1, 1))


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
        self.plot_height = self.figure.layout.height

        gui = server.gui
        self.plot_panel = gui.add_panel()
        with self.plot_panel.add_tab("Plots", icon=viser.Icon.CHART_LINE):
            gui.add_markdown(f"**{title}**: PSNR per image and possible causes. "
                             "The red needle marks the current frame.")
            self.plot = gui.add_plotly(self.figure, aspect=(PANEL_WIDTH - 40) / self.plot_height)
        self.image_panel = gui.add_panel()
        with self.image_panel.add_tab("Images", icon=viser.Icon.PHOTO):
            self.info = gui.add_markdown("")
            self.legends = self._legends()
            self.grid = gui.add_image(self._compose({}), format="jpeg", jpeg_quality=85)
            gui.add_markdown("Top: render | ground truth. Middle: color error | depth error (rendered vs. sensor "
                             "depth; red = the render has something in front of the measured surface).")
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
        """Grid: render | gt, color error | depth error, and the two error legends below.
        Missing images stay dark grey."""
        grid = np.full((2 * CELL_H + LEGEND_H, 2 * CELL_W, 3), BG[0], np.uint8)
        for kind, r, c in GRID:
            if kind in images:
                img = Image.fromarray(images[kind][..., :3]).resize((CELL_W, CELL_H), Image.BILINEAR)
                grid[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = np.asarray(img)
        for c, legend in enumerate(getattr(self, "legends", [])):
            grid[2 * CELL_H:, c * CELL_W:(c + 1) * CELL_W] = legend
        return grid

    def _legends(self) -> list[np.ndarray]:
        """Legends of the color error and depth error images, drawn from the export's color bars so the
        colors match exactly."""
        out = []
        for kind in ("error", "depth_error"):
            spec = self.data.image_legends.get(kind)
            if spec is not None:
                out.append(legend_image(spec, CELL_W, LEGEND_H))
                continue
            img = Image.new("RGB", (CELL_W, LEGEND_H), BG)
            ImageDraw.Draw(img).text((12, 12), f"no {kind.replace('_', ' ')} images in this run", fill=FG,
                                     font=font())
            out.append(np.asarray(img))
        return out

    def _show_images(self, i: int) -> None:
        images = {}
        for kind, *_ in GRID:
            try:
                images[kind] = iio.imread(self.data.image_path(kind, i))
            except (FileNotFoundError, OSError, KeyError):
                pass
        self.grid.image = self._compose(images)
        f = self.data.frames
        split = "test (held out)" if bool(f["is_test"][i]) else "train"
        lines = [f"**Frame {i + 1} / {self.data.count}** · t = {self.time[i]:.1f} s · **{split}**",
                 f"PSNR {f['psnr'][i]:.2f} dB · SSIM {f['ssim'][i]:.3f} · LPIPS {f['lpips'][i]:.3f}"]
        fmt = {"speed_mps": "speed {:.2f} m/s", "turn_rate_dps": "turn {:.1f} °/s",
               "pose_err_px": "timing error ≈ {:.1f} px", "sharpness": "sharpness {:.0f}",
               "brightness": "brightness {:.0f}"}
        extra = [text.format(f[k][i]) for k, text in fmt.items() if k in f]
        if extra:
            lines.append(" · ".join(extra))
        if "depth_err_med" in f:
            lines.append(f"depth error {f['depth_err_med'][i]:.2f} m · floaters {f['floater_frac'][i] * 100:.1f} % "
                         f"of {f['depth_valid'][i] * 100:.0f} % compared pixels")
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
        # No figure legend (it would take the rows' space): each row is labelled with its series names
        # in their colors, in its top left corner.
        for row, (title, series) in enumerate(rows, start=1):
            fig.update_yaxes(title_text=title, title_standoff=4, row=row, col=1)
            if series is None:
                names = [("train", TRAIN_COLOR), ("test (held out)", TEST_COLOR)]
            else:
                names = [(name, color) for key, name, color, _ in series if key in f]
            axis = "" if row == 1 else str(row)
            fig.add_annotation(xref=f"x{axis} domain", yref=f"y{axis} domain", x=0.005, y=1.0, xanchor="left",
                               yanchor="top", showarrow=False, bgcolor="rgba(255,255,255,0.75)",
                               text="  ".join(f'<span style="color:{c}">{n}</span>' for n, c in names))
        fig.update_xaxes(title_text="time (s)", row=len(rows), col=1)
        fig.update_layout(margin=dict(l=55, r=10, t=10, b=40), height=ROW_HEIGHT * len(rows) + 50, autosize=True,
                          template="plotly_white", showlegend=False,
                          font=dict(size=10), uirevision="keep", hovermode="x unified")
        return fig
