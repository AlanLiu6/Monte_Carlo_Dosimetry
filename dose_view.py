"""
dose_view.py: visualisation of the 2D Monte Carlo dose result (PySide6 + numpy only).

Main entry points
-----------------
DoseResultsPanel      Stand-alone window/widget. Call set_results(dose_gy, material_grid, dx, dy, ...)
SimulationWorker      QThread wrapper so the (slow) Python Monte Carlo loop does not freeze the GUI

Conventions (same as grid.py / simulate_beam):
    dose[row, col]    row index = depth (y, increasing downward), col index = lateral (x)
    dx, dy            voxel size in cm
    dose              Gy for the simulated histories (see note in the panel about normalisation)

Run this file directly for a demo with synthetic data:   python dose_view.py
"""
from __future__ import annotations

import sys
import traceback

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

MEV_TO_J = 1.602176634e-13

# --------------------------------------------------------------------------- colour map
_STOPS = np.array(
    [  # position, R, G, B  (a "turbo"-like map: low = dark blue, high = dark red)
        [0.00, 48, 18, 59],
        [0.15, 70, 107, 227],
        [0.30, 40, 188, 235],
        [0.45, 49, 235, 150],
        [0.60, 164, 252, 60],
        [0.75, 237, 208, 58],
        [0.90, 251, 100, 21],
        [1.00, 122, 4, 3],
    ],
    dtype=float,
)
_LUT = np.stack(
    [np.interp(np.linspace(0, 1, 256), _STOPS[:, 0], _STOPS[:, c]) for c in (1, 2, 3)],
    axis=1,
).astype(np.uint8)


def apply_colormap(norm: np.ndarray) -> np.ndarray:
    """norm in [0, 1] -> uint8 RGB array of shape norm.shape + (3,)."""
    idx = (np.clip(norm, 0.0, 1.0) * 255).astype(np.intp)
    return _LUT[idx]


def box_smooth(a: np.ndarray) -> np.ndarray:
    """3x3 box filter (edge-padded) to take the edge off Monte Carlo noise."""
    p = np.pad(a, 1, mode="edge")
    nr, nc = a.shape
    return sum(p[i : i + nr, j : j + nc] for i in range(3) for j in range(3)) / 9.0


def _nice_step(span: float, target: int = 6) -> float:
    raw = max(span, 1e-12) / target
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def _ticks(span: float) -> np.ndarray:
    step = _nice_step(span)
    return np.arange(0.0, span + 1e-9, step)


# --------------------------------------------------------------------------- dose map
class DoseMapWidget(QWidget):
    """Heat map of dose over the material grid, with isodose lines and a probe crosshair."""

    voxelHovered = Signal(int, int)  # (-1, -1) when the mouse leaves the map
    probeChanged = Signal(int, int)

    ISODOSE_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)  # fractions of max dose

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 420)
        self._dose: np.ndarray | None = None
        self._rel: np.ndarray | None = None
        self._mg: np.ndarray | None = None
        self._colour_map: dict[int, tuple[int, int, int]] = {}
        self._dx = self._dy = 0.1
        self._mode = "linear"
        self._threshold = 0.01
        self._alpha = 0.8
        self._show_materials = True
        self._show_isodose = True
        self._probe: tuple[int, int] | None = None
        self._image: QImage | None = None
        self.log_floor = 1e-3  # lowest relative dose shown in log mode

    # -- data / display state
    def set_data(self, dose, material_grid=None, dx=0.1, dy=0.1, colour_map=None):
        self._dose = None if dose is None else np.asarray(dose, dtype=float)
        self._mg = material_grid
        self._dx, self._dy = dx, dy
        if colour_map is not None:
            self._colour_map = colour_map
        self._rebuild()
        self.update()

    def set_display(self, mode=None, threshold=None, alpha=None, show_materials=None, show_isodose=None):
        if mode is not None:
            self._mode = mode
        if threshold is not None:
            self._threshold = threshold
        if alpha is not None:
            self._alpha = alpha
        if show_materials is not None:
            self._show_materials = show_materials
        if show_isodose is not None:
            self._show_isodose = show_isodose
        self._rebuild()
        self.update()

    def set_probe(self, row: int, col: int):
        self._probe = (row, col)
        self.update()

    # -- image construction
    def _rebuild(self):
        if self._dose is None or self._dose.size == 0:
            self._image = None
            self._rel = None
            return
        dose = self._dose
        nr, nc = dose.shape
        dmax = float(np.nanmax(dose))
        rel = np.clip(dose / dmax, 0.0, None) if np.isfinite(dmax) and dmax > 0 else np.zeros_like(dose)
        self._rel = rel

        thr = self._threshold
        if self._mode == "log":
            lo = min(max(thr, 1e-4), 0.5)
            self.log_floor = lo
            valid = (rel >= lo) & (rel > 0)
            norm = (np.log10(np.maximum(rel, lo)) - np.log10(lo)) / (-np.log10(lo))
        else:
            valid = (rel >= thr) & (rel > 0)
            norm = rel

        base = np.full((nr, nc, 3), 25, dtype=np.uint8)
        if self._show_materials and self._mg is not None and self._mg.shape == dose.shape:
            for mid, (r, g, b) in self._colour_map.items():
                base[self._mg == mid] = (r, g, b)

        a = self._alpha if self._show_materials else 1.0
        blended = base.astype(float) * (1.0 - a) + apply_colormap(norm).astype(float) * a
        out = base.astype(float)
        out[valid] = blended[valid]
        img = np.ascontiguousarray(out.astype(np.uint8))
        self._image = QImage(img.data, nc, nr, 3 * nc, QImage.Format.Format_RGB888).copy()

    # -- geometry
    _L, _T, _R, _B = 52, 12, 12, 40

    def _plot_rect(self) -> QRectF:
        if self._dose is None:
            return QRectF()
        nr, nc = self._dose.shape
        aw = max(1.0, self.width() - self._L - self._R)
        ah = max(1.0, self.height() - self._T - self._B)
        pw, ph = nc * self._dx, nr * self._dy
        s = min(aw / pw, ah / ph)
        w, h = pw * s, ph * s
        return QRectF(self._L + (aw - w) / 2, self._T, w, h)

    def _voxel_at(self, pos: QPointF):
        rect = self._plot_rect()
        if self._dose is None or not rect.contains(pos):
            return None
        nr, nc = self._dose.shape
        col = min(nc - 1, int((pos.x() - rect.x()) / rect.width() * nc))
        row = min(nr - 1, int((pos.y() - rect.y()) / rect.height() * nr))
        return row, col

    # -- painting
    def paintEvent(self, event):
        p = QPainter(self)
        fg = self.palette().color(QPalette.ColorRole.WindowText)
        if self._image is None:
            p.setPen(fg)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No results yet.\nRun a simulation.")
            return

        rect = self._plot_rect()
        p.drawImage(rect, self._image)  # nearest-neighbour: one crisp block per voxel

        if self._show_isodose:
            self._draw_isodose(p, rect)
        if self._probe is not None:
            self._draw_probe(p, rect)
        self._draw_axes(p, rect, fg)

    def _draw_isodose(self, p: QPainter, rect: QRectF):
        rel = self._rel
        nr, nc = rel.shape
        vw, vh = rect.width() / nc, rect.height() / nr
        p.setPen(QPen(QColor(255, 255, 255, 210), 1))
        for lvl in self.ISODOSE_LEVELS:
            m = rel >= lvl
            lines: list[QLineF] = []
            ii, jj = np.nonzero(m[:, :-1] != m[:, 1:])
            for i, j in zip(ii, jj):
                x = rect.x() + (j + 1) * vw
                y0 = rect.y() + i * vh
                lines.append(QLineF(x, y0, x, y0 + vh))
            ii, jj = np.nonzero(m[:-1, :] != m[1:, :])
            for i, j in zip(ii, jj):
                y = rect.y() + (i + 1) * vh
                x0 = rect.x() + j * vw
                lines.append(QLineF(x0, y, x0 + vw, y))
            if lines:
                p.drawLines(lines)

    def _draw_probe(self, p: QPainter, rect: QRectF):
        nr, nc = self._dose.shape
        row, col = self._probe
        cx = rect.x() + (col + 0.5) * rect.width() / nc
        cy = rect.y() + (row + 0.5) * rect.height() / nr
        pen = QPen(QColor(255, 255, 255), 1, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawLine(QLineF(cx, rect.top(), cx, rect.bottom()))
        p.drawLine(QLineF(rect.left(), cy, rect.right(), cy))

    def _draw_axes(self, p: QPainter, rect: QRectF, fg: QColor):
        nr, nc = self._dose.shape
        s = rect.width() / (nc * self._dx)  # pixels per cm
        p.setPen(QPen(fg, 1))
        p.drawRect(rect)
        for t in _ticks(nc * self._dx):  # lateral
            x = rect.x() + t * s
            p.drawLine(QLineF(x, rect.bottom(), x, rect.bottom() + 4))
            p.drawText(QRectF(x - 20, rect.bottom() + 5, 40, 14), Qt.AlignmentFlag.AlignCenter, f"{t:g}")
        for t in _ticks(nr * self._dy):  # depth
            y = rect.y() + t * s
            p.drawLine(QLineF(rect.left() - 4, y, rect.left(), y))
            p.drawText(
                QRectF(rect.left() - 46, y - 7, 40, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{t:g}",
            )
        p.drawText(
            QRectF(rect.x(), rect.bottom() + 20, rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            "Lateral position x (cm)",
        )
        p.save()
        p.translate(12, rect.y() + rect.height() / 2)
        p.rotate(-90)
        p.drawText(QRectF(-80, -8, 160, 16), Qt.AlignmentFlag.AlignCenter, "Depth y (cm)")
        p.restore()

    # -- mouse
    def mouseMoveEvent(self, event):
        v = self._voxel_at(event.position())
        self.voxelHovered.emit(*(v if v else (-1, -1)))

    def leaveEvent(self, event):
        self.voxelHovered.emit(-1, -1)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            v = self._voxel_at(event.position())
            if v:
                self._probe = v
                self.update()
                self.probeChanged.emit(*v)


# --------------------------------------------------------------------------- colour bar
class ColorBarWidget(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedWidth(92)
        self.setMinimumHeight(220)
        self._mode = "linear"
        self._lo = 1e-3
        self._dmax = 1.0
        self._units = "rel"

    def set_scale(self, mode: str, log_floor: float, dmax: float, units: str):
        self._mode, self._lo, self._dmax, self._units = mode, log_floor, dmax, units
        self.update()

    def _fmt(self, rel: float) -> str:
        if self._units == "rel":
            return f"{rel * 100:g}%"
        return f"{rel * self._dmax:.2e}"

    def paintEvent(self, event):
        p = QPainter(self)
        fg = self.palette().color(QPalette.ColorRole.WindowText)
        p.setPen(fg)
        p.drawText(QRectF(0, 0, self.width(), 18), Qt.AlignmentFlag.AlignCenter,
                   "Dose (% max)" if self._units == "rel" else "Dose (Gy)")
        bar = QRectF(8, 26, 16, max(10, self.height() - 40))
        grad = np.ascontiguousarray(_LUT[::-1].reshape(256, 1, 3))  # top = high
        p.drawImage(bar, QImage(grad.data, 1, 256, 3, QImage.Format.Format_RGB888).copy())
        p.drawRect(bar)

        if self._mode == "log":
            lo = np.log10(self._lo)
            ks = np.arange(int(np.ceil(lo)), 1)
            items = [(10.0 ** k, (k - lo) / (-lo)) for k in ks]
        else:
            items = [(f, f) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        for rel, pos in items:
            y = bar.bottom() - pos * bar.height()
            p.drawLine(QLineF(bar.right(), y, bar.right() + 4, y))
            p.drawText(QRectF(bar.right() + 6, y - 8, 60, 16),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._fmt(rel))


# --------------------------------------------------------------------------- 1D profile plot
class ProfilePlot(QWidget):
    def __init__(self, title: str, xlabel: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self._title, self._xlabel = title, xlabel
        self._x = self._y = None
        self._marker = None
        self._yfmt = lambda v: f"{v:g}"

    def set_data(self, x, y, marker=None, yfmt=None, title=None):
        self._x, self._y, self._marker = np.asarray(x), np.asarray(y), marker
        if yfmt:
            self._yfmt = yfmt
        if title:
            self._title = title
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        fg = self.palette().color(QPalette.ColorRole.WindowText)
        p.setPen(fg)
        p.drawText(QRectF(0, 0, self.width(), 18), Qt.AlignmentFlag.AlignCenter, self._title)
        plot = QRectF(66, 22, max(10, self.width() - 66 - 12), max(10, self.height() - 22 - 36))
        p.drawRect(plot)
        if self._x is None or len(self._x) < 2:
            return
        xmax = float(self._x[-1] + (self._x[1] - self._x[0]) / 2)
        ymax = float(np.nanmax(self._y))
        if not np.isfinite(ymax) or ymax <= 0:
            ymax = 1.0

        def to_px(xv, yv):
            return QPointF(plot.left() + xv / xmax * plot.width(), plot.bottom() - yv / ymax * plot.height())

        for t in _ticks(xmax):
            q = to_px(t, 0)
            p.drawLine(QLineF(q.x(), plot.bottom(), q.x(), plot.bottom() + 4))
            p.drawText(QRectF(q.x() - 20, plot.bottom() + 5, 40, 14), Qt.AlignmentFlag.AlignCenter, f"{t:g}")
        for f in (0.0, 0.5, 1.0):
            q = to_px(0, f * ymax)
            p.drawLine(QLineF(plot.left() - 4, q.y(), plot.left(), q.y()))
            p.drawText(QRectF(0, q.y() - 8, plot.left() - 7, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._yfmt(f * ymax))
        p.drawText(QRectF(plot.x(), plot.bottom() + 20, plot.width(), 14), Qt.AlignmentFlag.AlignCenter, self._xlabel)

        if self._marker is not None:
            p.setPen(QPen(QColor(150, 150, 150), 1, Qt.PenStyle.DashLine))
            q = to_px(self._marker, 0)
            p.drawLine(QLineF(q.x(), plot.top(), q.x(), plot.bottom()))
        p.setPen(QPen(QColor(220, 70, 40), 2))
        p.drawPolyline(QPolygonF([to_px(a, b) for a, b in zip(self._x, self._y)]))


# --------------------------------------------------------------------------- main panel
class DoseResultsPanel(QWidget):
    """Full results view. Shows as its own window when created without a parent."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Dose results")
        self.resize(900, 900)

        self._raw: np.ndarray | None = None
        self._disp: np.ndarray | None = None
        self._names: dict[int, str] = {}
        self._mg: np.ndarray | None = None
        self._dx = self._dy = 0.1
        self._probe: tuple[int, int] = (0, 0)

        # controls
        self.units_combo = QComboBox()
        self.units_combo.addItem("Relative (% of max)", "rel")
        self.units_combo.addItem("Absolute (Gy)", "abs")
        self.scale_combo = QComboBox()
        self.scale_combo.addItem("Linear", "linear")
        self.scale_combo.addItem("Logarithmic", "log")
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(80)
        self.alpha_slider.setFixedWidth(90)
        self.thr_spin = QDoubleSpinBox()
        self.thr_spin.setRange(0.0, 50.0)
        self.thr_spin.setDecimals(2)
        self.thr_spin.setValue(1.0)
        self.thr_spin.setSuffix(" %")
        self.chk_materials = QCheckBox("Show materials")
        self.chk_materials.setChecked(True)
        self.chk_iso = QCheckBox("Isodose lines")
        self.chk_iso.setChecked(True)
        self.chk_smooth = QCheckBox("Smooth 3x3")
        self.btn_png = QPushButton("Export image…")
        self.btn_csv = QPushButton("Export CSV…")

        row1 = QHBoxLayout()
        for w in (QLabel("Units:"), self.units_combo, QLabel("Scale:"), self.scale_combo,
                  QLabel("Threshold:"), self.thr_spin, QLabel("Dose opacity:"), self.alpha_slider):
            row1.addWidget(w)
        row1.addStretch()
        row2 = QHBoxLayout()
        for w in (self.chk_materials, self.chk_iso, self.chk_smooth):
            row2.addWidget(w)
        row2.addStretch()
        row2.addWidget(self.btn_png)
        row2.addWidget(self.btn_csv)

        # views
        self.map = DoseMapWidget()
        self.cbar = ColorBarWidget()
        map_row = QHBoxLayout()
        map_row.addWidget(self.map, stretch=1)
        map_row.addWidget(self.cbar)

        self.depth_plot = ProfilePlot("Depth dose", "Depth y (cm)")
        self.lat_plot = ProfilePlot("Lateral profile", "Lateral position x (cm)")
        prof_row = QHBoxLayout()
        prof_row.addWidget(self.depth_plot)
        prof_row.addWidget(self.lat_plot)

        self.hover_label = QLabel("Hover over the map for voxel values; click to set the profile position.")
        self.stats_label = QLabel("")
        self.stats_label.setWordWrap(True)

        lay = QVBoxLayout(self)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addLayout(map_row, stretch=3)
        lay.addLayout(prof_row, stretch=1)
        lay.addWidget(self.hover_label)
        lay.addWidget(self.stats_label)

        # wiring
        for sig in (self.units_combo.currentIndexChanged, self.scale_combo.currentIndexChanged,
                    self.alpha_slider.valueChanged, self.thr_spin.valueChanged,
                    self.chk_materials.toggled, self.chk_iso.toggled, self.chk_smooth.toggled):
            sig.connect(self._refresh)
        self.map.voxelHovered.connect(self._on_hover)
        self.map.probeChanged.connect(self._on_probe)
        self.btn_png.clicked.connect(self._export_image)
        self.btn_csv.clicked.connect(self._export_csv)

    # -- public API
    def set_results(
        self,
        dose_gy: np.ndarray,
        material_grid: np.ndarray | None = None,
        dx: float = 0.1,
        dy: float = 0.1,
        colour_map: dict[int, tuple[int, int, int]] | None = None,
        material_names: dict[int, str] | None = None,
        density_grid: np.ndarray | None = None,
        slice_thickness_cm: float = 1.0,
    ) -> None:
        self._raw = np.asarray(dose_gy, dtype=float)
        self._mg = None if material_grid is None else np.array(material_grid, copy=True)
        self._dx, self._dy = dx, dy
        self._names = material_names or {}
        self._colour_map = colour_map or {}
        self._density = density_grid
        self._thick = slice_thickness_cm
        self._probe = tuple(int(v) for v in np.unravel_index(np.argmax(self._raw), self._raw.shape))
        self.map.set_probe(*self._probe)
        self._update_stats()
        self._refresh()

    def clear(self) -> None:
        self._raw = self._disp = None
        self.map.set_data(None)
        self.stats_label.setText("")

    # -- internals
    def _refresh(self, *_):
        if self._raw is None:
            return
        self._disp = box_smooth(self._raw) if self.chk_smooth.isChecked() else self._raw
        mode = self.scale_combo.currentData()
        self.map.set_data(self._disp, self._mg, self._dx, self._dy, self._colour_map)
        self.map.set_display(
            mode=mode,
            threshold=self.thr_spin.value() / 100.0,
            alpha=self.alpha_slider.value() / 100.0,
            show_materials=self.chk_materials.isChecked(),
            show_isodose=self.chk_iso.isChecked(),
        )
        self.cbar.set_scale(mode, self.map.log_floor, float(self._disp.max()), self.units_combo.currentData())
        self._update_profiles()

    def _yfmt(self):
        return (lambda v: f"{v:.0f}") if self.units_combo.currentData() == "rel" else (lambda v: f"{v:.2e}")

    def _scale_profile(self, y: np.ndarray) -> np.ndarray:
        if self.units_combo.currentData() == "rel":
            m = float(self._disp.max())
            return y / m * 100.0 if m > 0 else y
        return y

    def _update_profiles(self):
        if self._disp is None:
            return
        row, col = self._probe
        nr, nc = self._disp.shape
        unit = "%" if self.units_combo.currentData() == "rel" else "Gy"
        self.depth_plot.set_data(
            (np.arange(nr) + 0.5) * self._dy, self._scale_profile(self._disp[:, col]),
            marker=(row + 0.5) * self._dy, yfmt=self._yfmt(),
            title=f"Depth dose at x = {(col + 0.5) * self._dx:.2f} cm  [{unit}]",
        )
        self.lat_plot.set_data(
            (np.arange(nc) + 0.5) * self._dx, self._scale_profile(self._disp[row, :]),
            marker=(col + 0.5) * self._dx, yfmt=self._yfmt(),
            title=f"Lateral profile at depth = {(row + 0.5) * self._dy:.2f} cm  [{unit}]",
        )

    def _update_stats(self):
        d = self._raw
        dmax = float(d.max())
        r, c = np.unravel_index(np.argmax(d), d.shape)
        nz = d > 0
        mean_nz = float(d[nz].mean()) if nz.any() else 0.0
        txt = (
            f"Max dose: {dmax:.3e} Gy at depth {(r + 0.5) * self._dy:.2f} cm, x = {(c + 0.5) * self._dx:.2f} cm   |   "
            f"Voxels with dose: {int(nz.sum())}/{d.size}   |   Mean over those voxels: {mean_nz:.3e} Gy"
        )
        if getattr(self, "_density", None) is not None:
            mass_kg = np.asarray(self._density) * self._dx * self._dy * self._thick * 1e-3
            e_j = float((d * mass_kg).sum())
            txt += f"   |   Total energy deposited: {e_j:.3e} J ({e_j / MEV_TO_J:.3e} MeV)"
        self.stats_label.setText(txt)

    def _on_probe(self, row: int, col: int):
        self._probe = (row, col)
        self._update_profiles()

    def _on_hover(self, row: int, col: int):
        if self._raw is None:
            return
        if row < 0:
            self.hover_label.setText("Hover over the map for voxel values; click to set the profile position.")
            return
        v = float(self._raw[row, col])
        dmax = float(self._raw.max())
        pct = 100.0 * v / dmax if dmax > 0 else 0.0
        mat = ""
        if self._mg is not None:
            mid = int(self._mg[row, col])
            mat = f"   |   {self._names.get(mid, f'Material {mid}')}"
        self.hover_label.setText(
            f"Voxel (row {row}, col {col})   depth {(row + 0.5) * self._dy:.2f} cm, x {(col + 0.5) * self._dx:.2f} cm"
            f"   |   {v:.3e} Gy ({pct:.1f}% of max){mat}"
        )

    def _export_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export image", "dose_map.png", "PNG image (*.png)")
        if path:
            self.grab().save(path)

    def _export_csv(self):
        if self._raw is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export dose", "dose_gy.csv", "CSV (*.csv)")
        if path:
            header = (f"dose [Gy]; rows = depth y (dy={self._dy} cm), cols = lateral x (dx={self._dx} cm)")
            np.savetxt(path, self._raw, delimiter=",", header=header)


# --------------------------------------------------------------------------- background worker
class SimulationWorker(QThread):
    """
    Runs func(*args, **kwargs) off the GUI thread.
        worker = SimulationWorker(simulate_beam, grid.copy(), material_db, dx, dy, ...)
        worker.result_ready.connect(on_done);  worker.failed.connect(on_error);  worker.start()
    Keep a reference to the worker (e.g. self._worker) until it finishes.
    """

    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, func, *args, parent=None, **kwargs):
        super().__init__(parent)
        self._func, self._args, self._kwargs = func, args, kwargs

    def run(self):
        try:
            self.result_ready.emit(self._func(*self._args, **self._kwargs))
        except Exception:
            self.failed.emit(traceback.format_exc())


# --------------------------------------------------------------------------- demo
if __name__ == "__main__":
    app = QApplication(sys.argv)

    n = 100
    grid = np.ones((n, n), dtype=int)
    grid[0:5, :] = 0
    grid[40:60, 40:60] = 2
    cmap = {0: (180, 220, 255), 1: (235, 195, 120), 2: (245, 240, 220)}
    names = {0: "Air (ID 0)", 1: "Adipose Tissue (ID 1)", 2: "Bone (ID 2)"}

    # synthetic build-up + exponential fall-off with a lateral gaussian, plus noise and a bone "shadow"
    yy, xx = np.mgrid[0:n, 0:n] * 0.1
    depth = np.maximum(yy - 0.5, 0)
    dose = (1 - np.exp(-depth / 0.15)) * np.exp(-depth / 4.0) * np.exp(-((xx - 5.0) ** 2) / (2 * 0.6**2))
    dose[grid == 2] *= 1.4
    rng = np.random.default_rng(0)
    dose *= 1 + 0.08 * rng.standard_normal(dose.shape)
    dose = np.clip(dose, 0, None) * 1e-12

    panel = DoseResultsPanel()
    panel.set_results(dose, grid, 0.1, 0.1, cmap, names)
    panel.show()
    sys.exit(app.exec())