"""Jendela utama aplikasi CitraLab."""

from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.image_io import dataset_dir, list_images, load_image, output_dir, save_image
from core.operations import OpResult
from core.registry import CATEGORIES, Operation, Param, get_operation, operations_for
from ui.image_view import ImageView


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)


class Worker(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        else:
            self.signals.finished.emit(result)


class HistogramDialog(QDialog):
    def __init__(self, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Histogram")
        self.resize(820, 520)

        layout = QVBoxLayout(self)
        figure = Figure(figsize=(7, 4), tight_layout=True)
        canvas = FigureCanvasQTAgg(figure)
        axis = figure.add_subplot(111)

        if image.ndim == 2:
            axis.hist(image.ravel(), bins=256, range=(0, 256), color="#444444")
        else:
            for index, color in enumerate(("#e53935", "#43a047", "#1e88e5")):
                axis.hist(
                    image[:, :, index].ravel(),
                    bins=256,
                    range=(0, 256),
                    color=color,
                    alpha=0.45,
                )
        axis.set_xlim(0, 255)
        axis.set_xlabel("Intensitas")
        axis.set_ylabel("Jumlah piksel")
        axis.grid(alpha=0.2)
        layout.addWidget(canvas)

        close_btn = QPushButton("Tutup")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CitraLab - Pengolahan Citra Digital")
        self.resize(1440, 880)

        self.current_path: Path | None = None
        self.original: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.undo_stack: list[np.ndarray | None] = []
        self.seed: tuple[int, int] | None = None
        self.current_op: Operation | None = None
        self.param_widgets: dict[str, QWidget] = {}
        self._busy = False

        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(2)

        self._build_actions()
        self._build_ui()
        self._populate_operations()
        self._update_actions()
        self.statusBar().showMessage("Siap. Buka folder dataset untuk mulai.")

    # ------------------------------------------------------------------
    # Pembangunan UI
    # ------------------------------------------------------------------
    def _build_actions(self) -> None:
        self.act_open_folder = QAction("Buka Folder", self)
        self.act_open_folder.triggered.connect(self.open_folder)

        self.act_open_image = QAction("Buka Gambar", self)
        self.act_open_image.triggered.connect(self.open_image)

        self.act_save = QAction("Simpan Hasil", self)
        self.act_save.triggered.connect(self.save_result)

        self.act_hist = QAction("Histogram", self)
        self.act_hist.triggered.connect(self.show_histogram)

        self.act_undo = QAction("Undo", self)
        self.act_undo.triggered.connect(self.undo)

        self.act_reset = QAction("Reset", self)
        self.act_reset.triggered.connect(self.reset_result)

        self.act_about = QAction("Tentang", self)
        self.act_about.triggered.connect(self.show_about)

        toolbar = self.addToolBar("Utama")
        toolbar.addAction(self.act_open_folder)
        toolbar.addAction(self.act_open_image)
        toolbar.addSeparator()
        toolbar.addAction(self.act_save)
        toolbar.addAction(self.act_hist)
        toolbar.addSeparator()
        toolbar.addAction(self.act_undo)
        toolbar.addAction(self.act_reset)
        toolbar.addSeparator()
        toolbar.addAction(self.act_about)

        file_menu = self.menuBar().addMenu("Berkas")
        file_menu.addAction(self.act_open_folder)
        file_menu.addAction(self.act_open_image)
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addSeparator()
        file_menu.addAction(self.act_reset)

        help_menu = self.menuBar().addMenu("Bantuan")
        help_menu.addAction(self.act_about)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # Kiri: daftar gambar
        left = QWidget()
        left.setMaximumWidth(300)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.addWidget(QLabel("<b>Daftar Gambar</b>"))
        self.image_list = QListWidget()
        self.image_list.currentItemChanged.connect(self._on_image_selected)
        left_layout.addWidget(self.image_list, 1)
        self.folder_label = QLabel("Belum ada folder.")
        self.folder_label.setWordWrap(True)
        left_layout.addWidget(self.folder_label)

        # Tengah: citra asli dan hasil
        center = QSplitter(Qt.Orientation.Horizontal)

        original_panel = QWidget()
        original_layout = QVBoxLayout(original_panel)
        original_layout.setContentsMargins(2, 2, 2, 2)
        original_layout.addWidget(QLabel("<b>Citra Asli</b>"))
        self.original_view = ImageView()
        self.original_view.clicked.connect(self._on_original_clicked)
        original_layout.addWidget(self.original_view, 1)

        result_panel = QWidget()
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(2, 2, 2, 2)
        result_layout.addWidget(QLabel("<b>Hasil</b>"))
        self.result_view = ImageView()
        result_layout.addWidget(self.result_view, 1)

        center.addWidget(original_panel)
        center.addWidget(result_panel)
        center.setSizes([500, 500])

        # Kanan: operasi dan parameter
        right = QWidget()
        right.setMinimumWidth(360)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.addWidget(QLabel("<b>Operasi</b>"))

        self.op_tree = QTreeWidget()
        self.op_tree.setHeaderHidden(True)
        self.op_tree.currentItemChanged.connect(self._on_operation_selected)
        right_layout.addWidget(self.op_tree, 1)

        self.form_container = QWidget()
        self.form_layout = QFormLayout(self.form_container)
        self.form_layout.setContentsMargins(4, 4, 4, 4)
        self.form_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setWidget(self.form_container)
        form_scroll.setMinimumHeight(190)
        right_layout.addWidget(form_scroll)

        self.hint_label = QLabel("Pilih operasi untuk melihat parameter.")
        self.hint_label.setWordWrap(True)
        right_layout.addWidget(self.hint_label)

        self.chain_check = QCheckBox("Terapkan ke hasil sebelumnya")
        self.chain_check.setChecked(True)
        right_layout.addWidget(self.chain_check)

        button_row = QHBoxLayout()
        self.apply_btn = QPushButton("Terapkan")
        self.apply_btn.clicked.connect(self.apply_operation)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset_result)
        button_row.addWidget(self.apply_btn)
        button_row.addWidget(self.undo_btn)
        button_row.addWidget(self.reset_btn)
        right_layout.addLayout(button_row)

        right_layout.addWidget(QLabel("<b>Log</b>"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setMinimumHeight(160)
        right_layout.addWidget(self.log_view)

        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setSizes([240, 820, 380])

    def _populate_operations(self) -> None:
        self.op_tree.clear()
        for key, name, description in CATEGORIES:
            top = QTreeWidgetItem([name])
            top.setToolTip(0, description)
            top.setData(0, Qt.ItemDataRole.UserRole, None)
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.op_tree.addTopLevelItem(top)
            for op in operations_for(key):
                child = QTreeWidgetItem([op.name])
                child.setData(0, Qt.ItemDataRole.UserRole, op.id)
                child.setToolTip(0, op.description)
                top.addChild(child)
            top.setExpanded(True)

    # ------------------------------------------------------------------
    # Membuka citra
    # ------------------------------------------------------------------
    def open_folder(self) -> None:
        start = dataset_dir()
        if not start.is_dir():
            start = Path.home()
        folder = QFileDialog.getExistingDirectory(
            self, "Pilih folder gambar", str(start)
        )
        if folder:
            self.load_folder(Path(folder))

    def open_image(self) -> None:
        start = dataset_dir()
        if not start.is_dir():
            start = Path.home()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Buka gambar",
            str(start),
            "Citra (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.dcm);;Semua file (*)",
        )
        if path:
            self.load_folder(Path(path).parent, select_path=Path(path))

    def load_folder(self, folder: Path, select_path: Path | None = None) -> None:
        images = list_images(folder)
        self.folder_label.setText(str(folder))
        self.image_list.blockSignals(True)
        self.image_list.clear()
        selected_row = 0
        for row, path in enumerate(images):
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.image_list.addItem(item)
            if select_path is not None and path == select_path:
                selected_row = row
        self.image_list.blockSignals(False)

        if not images:
            self.image_list.clearSelection()
            self.current_path = None
            self.original = None
            self.result = None
            self.undo_stack.clear()
            self.original_view.clear_image()
            self.result_view.clear_image()
            self.setWindowTitle("CitraLab - Pengolahan Citra Digital")
            self.log("Tidak ada file citra di folder ini.")
            self._update_actions()
            return

        self.image_list.setCurrentRow(selected_row)

    def _on_image_selected(self, current: QListWidgetItem | None, previous=None) -> None:
        if current is None:
            return
        path = current.data(Qt.ItemDataRole.UserRole)
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path) -> None:
        try:
            image = load_image(path)
        except Exception as exc:
            QMessageBox.critical(self, "Gagal membuka gambar", str(exc))
            return
        self.current_path = path
        self.original = image
        self.result = None
        self.undo_stack.clear()
        self.seed = None
        self.original_view.set_image(image)
        self.result_view.clear_image()
        self.setWindowTitle(f"CitraLab - {path.name}")
        self.statusBar().showMessage(
            f"{path.name}: {image.shape[1]}x{image.shape[0]}, "
            f"{'grayscale' if image.ndim == 2 else 'RGB'}"
        )
        self.log(f"Membuka {path.name} ({image.shape[1]}x{image.shape[0]}).")
        self._update_actions()

    # ------------------------------------------------------------------
    # Operasi dan parameter
    # ------------------------------------------------------------------
    def _on_operation_selected(self, current: QTreeWidgetItem | None, previous=None) -> None:
        if current is None:
            return
        op_id = current.data(0, Qt.ItemDataRole.UserRole)
        if not op_id:
            self.current_op = None
            self._clear_form()
            self.hint_label.setText("Pilih salah satu operasi di bawah kategori.")
            self.original_view.set_seed_mode(False)
            self.original_view.clear_marker()
            self._update_actions()
            return

        op = get_operation(str(op_id))
        if op is None:
            return
        self.current_op = op
        self.seed = None
        self._build_form(op)
        if op.interactive == "seed":
            self.hint_label.setText(
                "Klik gambar asli untuk memilih seed, lalu tekan Terapkan. "
                "Jika tidak diklik, seed memakai titik tengah."
            )
            self.original_view.set_seed_mode(True)
        else:
            self.hint_label.setText(op.description)
            self.original_view.set_seed_mode(False)
            self.original_view.clear_marker()
        self._update_actions()

    def _clear_form(self) -> None:
        self.param_widgets.clear()
        while self.form_layout.count():
            item = self.form_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _build_form(self, op: Operation) -> None:
        self._clear_form()
        if not op.params:
            self.form_layout.addRow(QLabel("Tidak ada parameter."))
            return
        for param in op.params:
            widget = self._make_param_widget(param)
            self.param_widgets[param.key] = widget
            self.form_layout.addRow(param.label, widget)

    def _make_param_widget(self, param: Param) -> QWidget:
        if param.kind == "int":
            widget = QSpinBox()
            widget.setRange(int(param.minimum or 0), int(param.maximum or 999999))
            widget.setSingleStep(max(1, int(param.step)))
            widget.setValue(int(param.default))
        elif param.kind == "float":
            widget = QDoubleSpinBox()
            widget.setDecimals(int(param.decimals))
            widget.setRange(float(param.minimum or 0), float(param.maximum or 1e9))
            widget.setSingleStep(float(param.step))
            widget.setValue(float(param.default))
        elif param.kind == "choice":
            widget = QComboBox()
            widget.addItems(list(param.choices))
            widget.setCurrentText(str(param.default))
        elif param.kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(param.default))
        else:
            widget = QLabel(str(param.default))
        if param.tooltip:
            widget.setToolTip(param.tooltip)
        return widget

    def _collect_params(self) -> dict:
        values = {}
        if self.current_op is None:
            return values
        for param in self.current_op.params:
            widget = self.param_widgets.get(param.key)
            if widget is None:
                continue
            if isinstance(widget, QSpinBox):
                values[param.key] = int(widget.value())
            elif isinstance(widget, QDoubleSpinBox):
                values[param.key] = float(widget.value())
            elif isinstance(widget, QComboBox):
                values[param.key] = widget.currentText()
            elif isinstance(widget, QCheckBox):
                values[param.key] = bool(widget.isChecked())
        return values

    # ------------------------------------------------------------------
    # Menjalankan operasi
    # ------------------------------------------------------------------
    def apply_operation(self) -> None:
        if self._busy:
            return
        if self.current_op is None:
            QMessageBox.information(self, "Belum ada operasi", "Pilih operasi terlebih dahulu.")
            return
        if self.original is None:
            QMessageBox.information(self, "Belum ada gambar", "Buka gambar terlebih dahulu.")
            return

        op = self.current_op
        params = self._collect_params()
        if op.interactive == "seed":
            input_image = self.original
            if self.seed is None:
                h, w = self.original.shape[:2]
                self.seed = (w // 2, h // 2)
                self.log(f"Seed default: {self.seed}.")
            params["seed"] = self.seed
        elif self.chain_check.isChecked() and self.result is not None:
            input_image = self.result
        else:
            input_image = self.original

        self._set_busy(True)
        worker = Worker(op.func, input_image.copy(), **params)
        worker.signals.finished.connect(self._on_operation_done)
        worker.signals.error.connect(self._on_operation_error)
        self.thread_pool.start(worker)

    def _on_operation_done(self, result) -> None:
        self._set_busy(False)
        if not isinstance(result, OpResult):
            QMessageBox.warning(self, "Hasil tidak valid", "Operasi tidak mengembalikan OpResult.")
            return
        self.undo_stack.append(None if self.result is None else self.result.copy())
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
        self.result = result.image
        self.result_view.set_image(result.image)
        op_name = self.current_op.name if self.current_op else "Operasi"
        self.log(f"[{op_name}] {result.message}")
        self.statusBar().showMessage(result.message)
        self._update_actions()

    def _on_operation_error(self, error: str) -> None:
        self._set_busy(False)
        self.log("ERROR:\n" + error)
        QMessageBox.critical(self, "Operasi gagal", error.splitlines()[-1] if error else "Terjadi kesalahan.")

    def _set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.op_tree.setEnabled(not busy)
        self.image_list.setEnabled(not busy)
        if busy:
            self.statusBar().showMessage("Memproses...")
        self._update_actions()

    # ------------------------------------------------------------------
    # Aksi hasil
    # ------------------------------------------------------------------
    def undo(self) -> None:
        if self._busy or not self.undo_stack:
            return
        self.result = self.undo_stack.pop()
        if self.result is None:
            self.result_view.clear_image()
        else:
            self.result_view.set_image(self.result)
        self.log("Undo.")
        self._update_actions()

    def reset_result(self) -> None:
        if self._busy:
            return
        self.result = None
        self.undo_stack.clear()
        self.seed = None
        self.result_view.clear_image()
        self.log("Hasil direset.")
        self._update_actions()

    def save_result(self) -> None:
        if self.result is None:
            QMessageBox.information(self, "Belum ada hasil", "Terapkan operasi terlebih dahulu.")
            return
        stem = self.current_path.stem if self.current_path else "hasil"
        default = output_dir() / f"{stem}_hasil.png"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Simpan hasil",
            str(default),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;TIFF (*.tif *.tiff)",
        )
        if not path:
            return
        try:
            save_image(path, self.result)
        except Exception as exc:
            QMessageBox.critical(self, "Gagal menyimpan", str(exc))
            return
        self.log(f"Hasil disimpan: {path}")
        self.statusBar().showMessage(f"Tersimpan: {path}")

    def show_histogram(self) -> None:
        image = self.result if self.result is not None else self.original
        if image is None:
            QMessageBox.information(self, "Belum ada gambar", "Buka gambar terlebih dahulu.")
            return
        HistogramDialog(image, self).exec()

    def _on_original_clicked(self, x: int, y: int) -> None:
        if self.current_op is not None and self.current_op.interactive == "seed":
            self.seed = (x, y)
            self.hint_label.setText(f"Seed dipilih: ({x}, {y}). Tekan Terapkan.")
            self.log(f"Seed region growing: ({x}, {y}).")

    def _update_actions(self) -> None:
        has_image = self.original is not None
        has_result = self.result is not None
        self.apply_btn.setEnabled(not self._busy and self.current_op is not None and has_image)
        self.undo_btn.setEnabled(not self._busy and bool(self.undo_stack))
        self.reset_btn.setEnabled(not self._busy and (has_result or bool(self.undo_stack)))
        self.act_save.setEnabled(not self._busy and has_result)
        self.act_hist.setEnabled(not self._busy and has_image)
        self.act_undo.setEnabled(not self._busy and bool(self.undo_stack))
        self.act_reset.setEnabled(not self._busy and (has_result or bool(self.undo_stack)))

    # ------------------------------------------------------------------
    # Lain-lain
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {message}")

    def closeEvent(self, event) -> None:
        if self._busy:
            self.thread_pool.waitForDone(2000)
        super().closeEvent(event)

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "Tentang CitraLab",
            "<h3>CitraLab</h3>"
            "<p>Aplikasi desktop pengolahan citra digital yang merangkum materi "
            "dari awal semester sampai Hough Circle.</p>"
            "<p>Dibangun dengan PySide6, OpenCV, scikit-image, SciPy, NumPy, "
            "Matplotlib, dan Pillow.</p>"
            "<p>Gunakan panel kiri untuk memilih gambar, panel kanan untuk memilih "
            "operasi, dan panel tengah untuk membandingkan citra asli dengan hasil.</p>",
        )
