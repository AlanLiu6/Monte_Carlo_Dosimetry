import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QWidget,
)

nx, ny = 100, 100
dx, dy = 0.1, 0.1 #cm/voxel

material_grid = np.ones((nx, ny), dtype=int)

def get_density_grid(material_grid: np.ndarray, material_db: dict):
    max_id = max(material_db.keys())
    density_map = np.zeros(max_id + 1, dtype=float)

    for material_id, properties in material_db.items():
        density_map[material_id] = float(properties["density"])
    return density_map[material_grid]

def paint_brush (
        material_grid: np.ndarray,
        row: int,
        col: int,
        material_id: int,
        radius: int =1,
        material_db: dict | None = None):
    if material_db is not None and material_id not in material_db:
        raise KeyError(f"Unknown MaterialID: {material_id}")
    nx, ny = material_grid.shape
    row_min = max(0, row - radius) #This ensures the radius of brush doesnt try to interact with row -1 etc
    row_max = min(nx, row + radius + 1) #Same with this, but not more than the bounds of material grid.
    col_min = max(0, col - radius)
    col_max = min(ny, col + radius + 1)

    material_grid[row_min:row_max, col_min:col_max] = material_id


class GridWidget (QWidget):
    def __init__(
        self,
        material_grid: np.ndarray,
        colour_map: dict[int, tuple[int, int, int]],
        material_db: dict | None = None,
        parent: QWidget | None = None,):
        

        super().__init__(parent) 
        #QWidget.__init__(parent) where parent is the container of an instance of QWidget that has other widgets
        #Parent will be in MainWindow to set up, it refers to the widget that owns the instance of this widget
        #QWidget.__init__(self, parent)
        #Run QWidget's setup code on the instance of GridWidget (self.canvas), and tell Qt that parent (container) is its parent.

        self.material_grid = material_grid
        self.colour_map = colour_map
        self.material_db = material_db
        self.active_material_id = next(iter(colour_map.keys()))
        self.brush_radius = 1
        self._drawing = False
        self.setMinimumSize(500, 500)

    def set_active_material(self, material_id: int) -> None:
        self.active_material_id = material_id

    def set_brush_radius(self, radius: int) -> None:
        self.brush_radius = max(0, radius)

    def _grid_to_qimage(self) -> QImage:
        nx, ny = self.material_grid.shape
        rgb = np.zeros((nx, ny, 3), dtype=np.uint8)
        for mat_id, (r, g, b) in self.colour_map.items():
            rgb[self.material_grid == mat_id] = (r, g, b)
        qimg = QImage(rgb.data, ny, nx, 3 * ny, QImage.Format.Format_RGB888)
        return qimg.copy()

    def _pos_to_voxel(self, x: float, y: float) -> tuple[int, int] | None:
        nx, ny = self.material_grid.shape
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return None

        col = int((x / w) * ny)
        row = int((y / h) * nx)
        row = max(0, min(nx - 1, row))
        col = max(0, min(ny - 1, col))
        return row, col

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        qimg = self._grid_to_qimage()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        painter.drawPixmap(0, 0, pixmap)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            voxel = self._pos_to_voxel(event.position().x(), event.position().y())
            if voxel is not None:
                paint_brush(
                    self.material_grid,
                    voxel[0],
                    voxel[1],
                    self.active_material_id,
                    radius=self.brush_radius,
                    material_db=self.material_db,
                )
                self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drawing and (event.buttons() & Qt.MouseButton.LeftButton):
            voxel = self._pos_to_voxel(event.position().x(), event.position().y())
            if voxel is not None:
                paint_brush(
                    self.material_grid,
                    voxel[0],
                    voxel[1],
                    self.active_material_id,
                    radius=self.brush_radius,
                    material_db=self.material_db,
                )
                self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = False

