"""Katalog operasi CitraLab.

Registry membuat UI bisa membangun daftar operasi dan form parameter secara
otomatis. Setiap operasi tetap berupa fungsi Python biasa di operations.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import operations as ops


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float = 1.0
    decimals: int = 0
    choices: tuple[str, ...] = ()
    tooltip: str = ""


@dataclass(frozen=True)
class Operation:
    id: str
    name: str
    category: str
    description: str
    func: Callable
    params: tuple[Param, ...] = field(default_factory=tuple)
    interactive: str | None = None


CATEGORIES: tuple[tuple[str, str, str], ...] = (
    (
        "dasar",
        "Dasar & Transformasi",
        "Membaca citra, grayscale, resize, rotasi, translasi, shear, normalisasi.",
    ),
    (
        "enhancement",
        "Peningkatan Mutu",
        "Brightness, inverse, gamma, filter spasial, konvolusi, FFT, low/high/band-pass.",
    ),
    (
        "edge",
        "Deteksi Tepi",
        "Sobel, Prewitt, dan Canny.",
    ),
    (
        "morphology",
        "Morfologi",
        "Operasi morfologi grayscale dan biner.",
    ),
    (
        "segmentation",
        "Segmentasi",
        "Threshold, region growing, watershed, active contour, dan K-Means.",
    ),
    (
        "feature",
        "Fitur & Analisis Objek",
        "Labelling, regionprops, hitung koin, pemisahan karakter, Hough Line/Circle.",
    ),
)


def _int(key: str, label: str, default: int, lo: int, hi: int, step: int = 1, tip: str = "") -> Param:
    return Param(key, label, "int", default, lo, hi, step, 0, (), tip)


def _float(key: str, label: str, default: float, lo: float, hi: float, step: float = 0.1, dec: int = 2, tip: str = "") -> Param:
    return Param(key, label, "float", default, lo, hi, step, dec, (), tip)


def _choice(key: str, label: str, default: str, choices: tuple[str, ...], tip: str = "") -> Param:
    return Param(key, label, "choice", default, choices=choices, tooltip=tip)


def _bool(key: str, label: str, default: bool, tip: str = "") -> Param:
    return Param(key, label, "bool", default, tooltip=tip)


_MODE = _choice("mode", "Tampilan", "Overlay", ("Overlay", "Mask", "Foreground"))
_MORPH_SHAPE = _choice("shape", "Bentuk kernel", "Rect", ("Rect", "Ellipse", "Cross"))


def _morph_params(default_kernel: int = 3) -> tuple[Param, ...]:
    return (
        _int("kernel", "Ukuran kernel", default_kernel, 1, 51, 2, "Harus ganjil; otomatis dibulatkan."),
        _int("iterations", "Iterasi", 1, 1, 20),
        _MORPH_SHAPE,
    )


def _binary_morph_params() -> tuple[Param, ...]:
    return (
        _choice("threshold_mode", "Mode threshold", "Otsu", ("Otsu", "Manual")),
        _float("threshold", "Threshold manual", 127, 0, 255, 1, 0),
        _bool("invert", "Invert biner", False),
        _int("kernel", "Ukuran kernel", 3, 1, 51, 2),
        _int("iterations", "Iterasi", 1, 1, 20),
        _MORPH_SHAPE,
    )


OPERATIONS: tuple[Operation, ...] = (
    # Dasar & transformasi -------------------------------------------------
    Operation(
        "grayscale", "Konversi Grayscale", "dasar",
        "Mengubah citra RGB menjadi grayscale.",
        ops.grayscale,
    ),
    Operation(
        "resize", "Resize / Zoom / Scale", "dasar",
        "Memperbesar atau memperkecil citra dengan beberapa metode interpolasi.",
        ops.resize_image,
        (
            _float("scale", "Skala", 1.5, 0.1, 5.0, 0.1, 2),
            _choice("interpolation", "Interpolasi", "Linear", ("Linear", "Area", "Cubic", "Nearest")),
        ),
    ),
    Operation(
        "rotate", "Rotasi", "dasar",
        "Rotasi dengan getRotationMatrix2D dan warpAffine.",
        ops.rotate_image,
        (
            _float("angle", "Sudut (derajat)", 15, -180, 180, 1, 1),
            _float("scale", "Skala", 1.0, 0.1, 3.0, 0.1, 2),
            _bool("expand", "Perluas kanvas", True),
        ),
    ),
    Operation(
        "translate", "Translasi", "dasar",
        "Menggeser citra sebesar dx dan dy.",
        ops.translate_image,
        (
            _int("tx", "dx", 50, -1000, 1000),
            _int("ty", "dy", 30, -1000, 1000),
        ),
    ),
    Operation(
        "shear", "Shearing", "dasar",
        "Transformasi affine shear pada sumbu x dan y.",
        ops.shear_image,
        (
            _float("shear_x", "Shear x", 0.25, -2.0, 2.0, 0.05, 2),
            _float("shear_y", "Shear y", 0.0, -2.0, 2.0, 0.05, 2),
        ),
    ),
    Operation(
        "normalize", "Normalisasi Min-Max", "dasar",
        "Normalisasi min-max per kanal ke rentang 0..255.",
        ops.normalize_minmax,
    ),
    # Peningkatan mutu -----------------------------------------------------
    Operation(
        "brightness", "Brightness", "enhancement",
        "Menambah/mengurangi nilai piksel dengan clipping 0..255.",
        ops.brightness,
        (_int("value", "Nilai brightness", 50, -255, 255),),
    ),
    Operation(
        "inverse", "Image Inverse / Negatif", "enhancement",
        "Membalik intensitas dengan 255 - piksel.",
        ops.image_inverse,
    ),
    Operation(
        "gamma", "Gamma / Power Law", "enhancement",
        "Koreksi gamma: (piksel/255)^gamma * 255.",
        ops.gamma_correction,
        (_float("gamma", "Gamma", 0.8, 0.1, 5.0, 0.05, 2),),
    ),
    Operation(
        "gaussian_blur", "Gaussian Blur", "enhancement",
        "Penghalusan dengan Gaussian kernel.",
        ops.gaussian_blur,
        (
            _int("kernel", "Ukuran kernel", 5, 1, 51, 2),
            _float("sigma", "Sigma", 0.0, 0.0, 20.0, 0.5, 1),
        ),
    ),
    Operation(
        "mean_filter", "Mean Filter", "enhancement",
        "Filter rata-rata dengan padding wrap.",
        ops.mean_filter,
        (_int("kernel", "Ukuran kernel", 3, 1, 31, 2),),
    ),
    Operation(
        "median_filter", "Median Filter", "enhancement",
        "Filter median dengan padding wrap.",
        ops.median_filter,
        (_int("kernel", "Ukuran kernel", 3, 1, 31, 2),),
    ),
    Operation(
        "midpoint_filter", "Mid-point Filter", "enhancement",
        "Filter midpoint: (minimum + maximum) / 2.",
        ops.midpoint_filter,
        (_int("kernel", "Ukuran kernel", 3, 1, 31, 2),),
    ),
    Operation(
        "min_filter", "Minimum Filter", "enhancement",
        "Filter minimum (erosi) pada window.",
        ops.min_filter,
        (_int("kernel", "Ukuran kernel", 3, 1, 31, 2),),
    ),
    Operation(
        "max_filter", "Maximum Filter", "enhancement",
        "Filter maximum (dilasi) pada window.",
        ops.max_filter,
        (_int("kernel", "Ukuran kernel", 3, 1, 31, 2),),
    ),
    Operation(
        "convolution", "Konvolusi Kernel", "enhancement",
        "Konvolusi 3x3 dengan pilihan kernel rata-rata, sharpen, Laplacian, emboss, deteksi tepi.",
        ops.convolution,
        (
            _choice(
                "kernel_name", "Kernel", "Rata-rata 3x3",
                ("Rata-rata 3x3", "Sharpen", "Laplacian", "Emboss", "Deteksi Tepi"),
            ),
        ),
    ),
    Operation(
        "fft_spectrum", "FFT 2D & Spektrum", "enhancement",
        "Menampilkan spektrum frekuensi (log magnitude).",
        ops.fft_spectrum,
    ),
    Operation(
        "lowpass", "Low-Pass Filter", "enhancement",
        "Low-pass Ideal, Butterworth, atau Gaussian.",
        ops.lowpass_filter,
        (
            _choice("filter_type", "Jenis filter", "Gaussian", ("Ideal", "Butterworth", "Gaussian")),
            _float("cutoff", "Cutoff D0", 30, 1, 300, 1, 1),
            _int("order", "Order (Butterworth)", 2, 1, 10),
        ),
    ),
    Operation(
        "highpass", "High-Pass Filter", "enhancement",
        "High-pass Ideal, Butterworth, atau Gaussian.",
        ops.highpass_filter,
        (
            _choice("filter_type", "Jenis filter", "Gaussian", ("Ideal", "Butterworth", "Gaussian")),
            _float("cutoff", "Cutoff D0", 30, 1, 300, 1, 1),
            _int("order", "Order (Butterworth)", 2, 1, 10),
        ),
    ),
    Operation(
        "bandpass", "Band-Pass Filter", "enhancement",
        "Band-pass Ideal, Butterworth, atau Gaussian.",
        ops.bandpass_filter,
        (
            _choice("filter_type", "Jenis filter", "Gaussian", ("Ideal", "Butterworth", "Gaussian")),
            _float("low_cutoff", "Cutoff bawah", 15, 1, 300, 1, 1),
            _float("high_cutoff", "Cutoff atas", 60, 1, 300, 1, 1),
            _int("order", "Order (Butterworth)", 2, 1, 10),
        ),
    ),
    # Deteksi tepi ---------------------------------------------------------
    Operation(
        "sobel", "Sobel", "edge",
        "Deteksi tepi turunan pertama dengan operator Sobel.",
        ops.sobel_edge,
    ),
    Operation(
        "prewitt", "Prewitt", "edge",
        "Deteksi tepi turunan pertama dengan operator Prewitt.",
        ops.prewitt_edge,
    ),
    Operation(
        "canny", "Canny", "edge",
        "Deteksi tepi Canny dengan dua threshold.",
        ops.canny_edge,
        (
            _int("threshold1", "Threshold 1", 100, 0, 255),
            _int("threshold2", "Threshold 2", 200, 0, 255),
            _choice("aperture", "Aperture", "3", ("3", "5", "7")),
        ),
    ),
    # Morfologi grayscale --------------------------------------------------
    Operation(
        "gray_erode", "Erosi Grayscale", "morphology",
        "Morfologi erosi pada citra grayscale.",
        ops.gray_erode, _morph_params(3),
    ),
    Operation(
        "gray_dilate", "Dilasi Grayscale", "morphology",
        "Morfologi dilasi pada citra grayscale.",
        ops.gray_dilate, _morph_params(3),
    ),
    Operation(
        "gray_opening", "Opening Grayscale", "morphology",
        "Opening = erosi lalu dilasi.",
        ops.gray_opening, _morph_params(3),
    ),
    Operation(
        "gray_closing", "Closing Grayscale", "morphology",
        "Closing = dilasi lalu erosi.",
        ops.gray_closing, _morph_params(3),
    ),
    Operation(
        "gray_gradient", "Morphological Gradient", "morphology",
        "Gradient morfologi = dilasi - erosi.",
        ops.morphological_gradient, _morph_params(3),
    ),
    Operation(
        "top_hat", "Top Hat / White Hat", "morphology",
        "Top hat = citra asli - opening.",
        ops.top_hat, _morph_params(13),
    ),
    Operation(
        "black_hat", "Black Hat", "morphology",
        "Black hat = closing - citra asli.",
        ops.black_hat, _morph_params(13),
    ),
    # Morfologi biner ------------------------------------------------------
    Operation(
        "binary_erode", "Erosi Biner", "morphology",
        "Binerkan citra lalu lakukan erosi.",
        ops.binary_erode, _binary_morph_params(),
    ),
    Operation(
        "binary_dilate", "Dilasi Biner", "morphology",
        "Binerkan citra lalu lakukan dilasi.",
        ops.binary_dilate, _binary_morph_params(),
    ),
    Operation(
        "binary_opening", "Opening Biner", "morphology",
        "Binerkan citra lalu lakukan opening.",
        ops.binary_opening, _binary_morph_params(),
    ),
    Operation(
        "binary_closing", "Closing Biner", "morphology",
        "Binerkan citra lalu lakukan closing.",
        ops.binary_closing, _binary_morph_params(),
    ),
    # Segmentasi -----------------------------------------------------------
    Operation(
        "otsu", "Otsu Thresholding", "segmentation",
        "Threshold otomatis Otsu.",
        ops.otsu_threshold,
        (_bool("invert", "Invert biner", False), _MODE),
    ),
    Operation(
        "manual_threshold", "Threshold Manual", "segmentation",
        "Threshold manual pada nilai tertentu.",
        ops.manual_threshold,
        (
            _int("threshold", "Threshold", 127, 0, 255),
            _bool("invert", "Invert biner", False),
            _MODE,
        ),
    ),
    Operation(
        "renyi", "Renyi Entropy Thresholding", "segmentation",
        "Threshold berdasarkan entropi Renyi.",
        ops.renyi_threshold,
        (
            _float("alpha", "Alpha", 0.5, 0.1, 10.0, 0.1, 2),
            _bool("invert", "Invert biner", False),
            _MODE,
        ),
    ),
    Operation(
        "adaptive", "Adaptive Thresholding", "segmentation",
        "Threshold lokal dengan metode mean atau Gaussian.",
        ops.adaptive_threshold,
        (
            _int("block_size", "Block size", 41, 3, 151, 2),
            _float("offset", "Offset", 10.0, -50.0, 50.0, 1.0, 1),
            _choice("method", "Metode", "Gaussian", ("Gaussian", "Mean")),
            _bool("invert", "Invert biner", False),
            _MODE,
        ),
    ),
    Operation(
        "kmeans", "K-Means Clustering", "segmentation",
        "Segmentasi warna dengan K-Means (cv2.kmeans).",
        ops.kmeans_segmentation,
        (
            _int("k", "Jumlah cluster", 4, 2, 8),
            _int("attempts", "Attempts", 10, 1, 20),
            _int("max_dim", "Maks dimensi proses", 512, 128, 1024, 64),
        ),
    ),
    Operation(
        "region_growing", "Region Growing", "segmentation",
        "Tumbuhkan region dari seed dengan toleransi intensitas. Klik gambar asli untuk memilih seed.",
        ops.region_growing,
        (
            _int("tolerance", "Toleransi", 20, 1, 100),
            _choice("connectivity", "Konektivitas", "8", ("8", "4")),
            _MODE,
        ),
        interactive="seed",
    ),
    Operation(
        "watershed", "Watershed", "segmentation",
        "Marker-based watershed dengan distance transform.",
        ops.watershed_segmentation,
        (
            _int("min_distance", "Min distance", 20, 1, 100),
            _choice("mode", "Tampilan", "Overlay", ("Overlay", "Boundaries", "Foreground")),
        ),
    ),
    Operation(
        "active_contour", "Active Contour / Snake", "segmentation",
        "Segmentasi kontur aktif dari inisialisasi lingkaran.",
        ops.active_contour_segmentation,
        (
            _int("iterations", "Iterasi", 250, 10, 1000, 10),
            _float("alpha", "Alpha", 0.015, 0.001, 1.0, 0.001, 3),
            _float("beta", "Beta", 10.0, 0.0, 50.0, 1.0, 1),
            _float("gamma", "Gamma", 0.001, 0.0, 1.0, 0.001, 3),
            _MODE,
        ),
    ),
    # Fitur & analisis objek ----------------------------------------------
    Operation(
        "labelling", "Labelling / Regionprops", "feature",
        "Label objek, filter area minimum, gambar bounding box/centroid.",
        ops.labelling_objects,
        (
            _int("min_area", "Area minimum", 50, 1, 100000, 10),
            _bool("invert", "Invert biner", False),
            _choice("draw", "Gambar", "Boxes & Label", ("Boxes & Label", "Boxes", "Labels")),
            _choice("connectivity", "Konektivitas", "8", ("8", "4")),
        ),
    ),
    Operation(
        "count_coins", "Hitung Koin per Ukuran", "feature",
        "Hitung objek dan kelompokkan berdasarkan histogram luas.",
        ops.count_coins,
        (
            _int("min_area", "Area minimum", 100, 1, 100000, 10),
            _int("bins", "Jumlah kelompok ukuran", 3, 1, 6),
            _bool("invert", "Invert biner", False),
        ),
    ),
    Operation(
        "text_characters", "Pemisahan Karakter Teks", "feature",
        "Segmentasi karakter dari citra teks dan opsional simpan crop.",
        ops.text_characters,
        (
            _int("min_area", "Area minimum", 10, 1, 10000),
            _bool("dark_text", "Teks gelap di latar terang", True),
            _bool("draw", "Gambar bounding box", True),
            _bool("save_crops", "Simpan crop karakter", False),
        ),
    ),
    Operation(
        "hough_line", "Hough Line Transform", "feature",
        "Deteksi garis lurus dengan Canny + HoughLines.",
        ops.hough_line,
        (
            _int("canny_low", "Canny low", 50, 0, 255),
            _int("canny_high", "Canny high", 150, 0, 255),
            _int("threshold", "Hough threshold", 120, 1, 500),
            _float("rho", "Resolusi rho", 1.0, 0.1, 10.0, 0.1, 1),
            _float("theta_deg", "Resolusi theta (derajat)", 1.0, 0.1, 10.0, 0.1, 1),
            _int("max_lines", "Maks garis", 50, 1, 200),
        ),
    ),
    Operation(
        "hough_circle", "Hough Circle Transform", "feature",
        "Deteksi lingkaran dengan Gaussian blur + HoughCircles.",
        ops.hough_circle,
        (
            _float("dp", "dp", 1.0, 0.5, 5.0, 0.1, 1),
            _int("min_dist", "Min distance", 30, 1, 500),
            _int("param1", "param1 (Canny high)", 100, 1, 500),
            _int("param2", "param2 (akumulator)", 35, 1, 200),
            _int("min_radius", "Radius minimum", 10, 0, 500),
            _int("max_radius", "Radius maksimum", 150, 1, 1000),
            _int("blur", "Blur kernel", 9, 1, 31, 2),
        ),
    ),
)


_OPERATION_MAP = {op.id: op for op in OPERATIONS}


def get_operation(operation_id: str) -> Operation | None:
    return _OPERATION_MAP.get(operation_id)


def operations_for(category: str) -> list[Operation]:
    return [op for op in OPERATIONS if op.category == category]
