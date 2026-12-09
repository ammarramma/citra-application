"""Widget tampilan citra dengan zoom, pan, dan pemilihan seed."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class ImageView(QGraphicsView):
    clicked = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self._has_image = False
        self._image_size = (0, 0)
        self._seed_mode = False
        self._marker_items: list = []

        self.setBackgroundBrush(QColor("#1f2124"))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHints(
            QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing
        )
        self.setMinimumSize(320, 240)

    # ------------------------------------------------------------------
    # Gambar
    # ------------------------------------------------------------------
    def set_image(self, image: np.ndarray | None) -> None:
        if image is None:
            self.clear_image()
            return
        arr = np.ascontiguousarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            qimg = QImage(
                arr.data, w, h, arr.strides[0], QImage.Format.Format_Grayscale8
            ).copy()
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            h, w = arr.shape[:2]
            rgb = np.ascontiguousarray(arr[:, :, :3])
            qimg = QImage(
                rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888
            ).copy()
        else:
            raise ValueError("Format citra tidak didukung.")

        self._clear_marker()
        self._item.setPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self._image_size = (w, h)
        self._has_image = True
        self.fit()

    def clear_image(self) -> None:
        self._item.setPixmap(QPixmap())
        self._scene.setSceneRect(QRectF())
        self._has_image = False
        self._image_size = (0, 0)
        self._clear_marker()

    def fit(self) -> None:
        if self._has_image:
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_seed_mode(self, enabled: bool) -> None:
        self._seed_mode = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    # ------------------------------------------------------------------
    # Marker seed
    # ------------------------------------------------------------------
    def _clear_marker(self) -> None:
        for item in self._marker_items:
            if item.scene() is not None:
                self._scene.removeItem(item)
        self._marker_items.clear()

    def clear_marker(self) -> None:
        self._clear_marker()

    def set_marker(self, x: int, y: int) -> None:
        self._clear_marker()
        pen = QPen(QColor("#ff3b30"), 2)
        ellipse = self._scene.addEllipse(x - 7, y - 7, 14, 14, pen)
        line_h = self._scene.addLine(x - 11, y, x + 11, y, pen)
        line_v = self._scene.addLine(x, y - 11, x, y + 11, pen)
        for item in (ellipse, line_h, line_v):
            item.setZValue(10)
            self._marker_items.append(item)

    # ------------------------------------------------------------------
    # Event
    # ------------------------------------------------------------------
    def wheelEvent(self, event) -> None:
        if not self._has_image:
            super().wheelEvent(event)
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if (
            self._seed_mode
            and self._has_image
            and event.button() == Qt.MouseButton.LeftButton
        ):
            pos = self.mapToScene(event.position().toPoint())
            x, y = int(pos.x()), int(pos.y())
            w, h = self._image_size
            if 0 <= x < w and 0 <= y < h:
                self.set_marker(x, y)
                self.clicked.emit(x, y)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if self._has_image:
            self.fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
