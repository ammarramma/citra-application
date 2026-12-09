"""Kumpulan operasi pengolahan citra yang dipelajari di kelas.

Semua fungsi publik menerima array uint8 (grayscale HxW atau RGB HxWx3)
dan mengembalikan OpResult agar UI bisa menampilkan pesan proses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon2mask
from skimage.feature import peak_local_max
from skimage.filters import gaussian, prewitt, sobel, threshold_local, threshold_otsu
from skimage.measure import label as sk_label
from skimage.measure import regionprops
from skimage.segmentation import active_contour, mark_boundaries
from skimage.segmentation import watershed as sk_watershed

from .image_io import output_dir, save_image


@dataclass
class OpResult:
    image: np.ndarray
    message: str = ""


# ---------------------------------------------------------------------------
# Helper umum
# ---------------------------------------------------------------------------

def _as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _as_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _display_float(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    lo, hi = float(np.min(image)), float(np.max(image))
    if hi - lo < 1e-9:
        return np.zeros(image.shape, dtype=np.uint8)
    return ((image - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)


def _odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _kernel(size: int, shape: str = "Rect") -> np.ndarray:
    shapes = {
        "Rect": cv2.MORPH_RECT,
        "Ellipse": cv2.MORPH_ELLIPSE,
        "Cross": cv2.MORPH_CROSS,
    }
    size = _odd(size)
    return cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_RECT), (size, size))


def _per_channel(image: np.ndarray, fn) -> np.ndarray:
    if image.ndim == 2:
        return fn(image)
    channels = [fn(image[:, :, i]) for i in range(image.shape[2])]
    return np.dstack(channels)


def _wrap_pad(image: np.ndarray, pad: int) -> np.ndarray:
    return cv2.copyMakeBorder(
        image, pad, pad, pad, pad, borderType=cv2.BORDER_WRAP
    )


def _overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    mode: str,
    color: tuple[int, int, int] = (255, 40, 40),
) -> np.ndarray:
    mask = mask.astype(bool)
    if mode == "Mask":
        return (mask.astype(np.uint8) * 255)
    rgb = _as_rgb(image)
    if mode == "Foreground":
        out = np.zeros_like(rgb)
        out[mask] = rgb[mask]
        return out
    out = rgb.copy()
    color_arr = np.array(color, dtype=np.float32)
    out[mask] = (
        out[mask].astype(np.float32) * 0.55 + color_arr * 0.45
    ).astype(np.uint8)
    return out


def _binary_from(
    image: np.ndarray,
    threshold_mode: str = "Otsu",
    threshold: float = 127,
    invert: bool = False,
) -> tuple[np.ndarray, float]:
    gray = _as_gray(image)
    if threshold_mode == "Otsu":
        value = float(threshold_otsu(gray))
    else:
        value = float(threshold)
    binary = (gray > value).astype(np.uint8) * 255
    if invert:
        binary = 255 - binary
    return binary, value


def _resize_max(image: np.ndarray, max_dim: int = 512) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, float(max_dim) / max(h, w))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


# ---------------------------------------------------------------------------
# Dasar & transformasi
# ---------------------------------------------------------------------------

def grayscale(image: np.ndarray, **_: Any) -> OpResult:
    if image.ndim == 2:
        return OpResult(image.copy(), "Citra sudah grayscale.")
    return OpResult(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), "Citra dikonversi ke grayscale.")


def resize_image(image: np.ndarray, scale: float = 1.5, interpolation: str = "Linear", **_: Any) -> OpResult:
    h, w = image.shape[:2]
    nw, nh = max(1, round(w * float(scale))), max(1, round(h * float(scale)))
    methods = {
        "Linear": cv2.INTER_LINEAR,
        "Area": cv2.INTER_AREA,
        "Cubic": cv2.INTER_CUBIC,
        "Nearest": cv2.INTER_NEAREST,
    }
    out = cv2.resize(image, (nw, nh), interpolation=methods.get(interpolation, cv2.INTER_LINEAR))
    return OpResult(out, f"Ukuran {w}x{h} menjadi {nw}x{nh}.")


def rotate_image(image: np.ndarray, angle: float = 15, scale: float = 1.0, expand: bool = True, **_: Any) -> OpResult:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), float(scale))
    if expand:
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        matrix[0, 2] += nw / 2.0 - center[0]
        matrix[1, 2] += nh / 2.0 - center[1]
    else:
        nw, nh = w, h
    out = cv2.warpAffine(image, matrix, (nw, nh), borderValue=0)
    return OpResult(out, f"Rotasi {angle:.1f} derajat, skala {scale:.2f}.")


def translate_image(image: np.ndarray, tx: int = 50, ty: int = 30, **_: Any) -> OpResult:
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, float(tx)], [0, 1, float(ty)]])
    out = cv2.warpAffine(image, matrix, (w, h), borderValue=0)
    return OpResult(out, f"Translasi dx={tx}, dy={ty}.")


def shear_image(image: np.ndarray, shear_x: float = 0.25, shear_y: float = 0.0, **_: Any) -> OpResult:
    h, w = image.shape[:2]
    matrix = np.float32([[1, float(shear_x), 0], [float(shear_y), 1, 0]])
    out = cv2.warpAffine(image, matrix, (w, h), borderValue=0)
    return OpResult(out, f"Shear x={shear_x:.2f}, y={shear_y:.2f}.")


def normalize_minmax(image: np.ndarray, **_: Any) -> OpResult:
    if image.ndim == 2:
        out = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    else:
        channels = [
            cv2.normalize(image[:, :, i], None, 0, 255, cv2.NORM_MINMAX)
            for i in range(image.shape[2])
        ]
        out = np.dstack(channels)
    return OpResult(out.astype(np.uint8), "Normalisasi min-max per kanal ke rentang 0..255.")


# ---------------------------------------------------------------------------
# Peningkatan mutu: point processing
# ---------------------------------------------------------------------------

def brightness(image: np.ndarray, value: int = 50, **_: Any) -> OpResult:
    out = np.clip(image.astype(np.int16) + int(value), 0, 255).astype(np.uint8)
    return OpResult(out, f"Brightness {value:+d}, clipping 0..255.")


def image_inverse(image: np.ndarray, **_: Any) -> OpResult:
    return OpResult((255 - image).astype(np.uint8), "Inverse/negatif: 255 - piksel.")


def gamma_correction(image: np.ndarray, gamma: float = 0.8, **_: Any) -> OpResult:
    arr = image.astype(np.float32) / 255.0
    out = np.power(np.clip(arr, 0, 1), float(gamma)) * 255.0
    return OpResult(_to_uint8(out), f"Gamma/power law dengan gamma={gamma:.2f}.")


# ---------------------------------------------------------------------------
# Peningkatan mutu: filter spasial
# ---------------------------------------------------------------------------

def gaussian_blur(image: np.ndarray, kernel: int = 5, sigma: float = 0.0, **_: Any) -> OpResult:
    k = _odd(kernel)
    out = cv2.GaussianBlur(image, (k, k), float(sigma))
    return OpResult(out, f"Gaussian blur kernel {k}x{k}, sigma={sigma:.2f}.")


def mean_filter(image: np.ndarray, kernel: int = 3, **_: Any) -> OpResult:
    k = _odd(kernel)
    pad = k // 2
    padded = _wrap_pad(image, pad)
    out = cv2.blur(padded, (k, k))
    out = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return OpResult(out, f"Mean filter {k}x{k} dengan padding wrap.")


def median_filter(image: np.ndarray, kernel: int = 3, **_: Any) -> OpResult:
    k = _odd(kernel)
    pad = k // 2
    padded = _wrap_pad(image, pad)
    out = _per_channel(padded, lambda ch: cv2.medianBlur(ch, k))
    out = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return OpResult(out, f"Median filter {k}x{k} dengan padding wrap.")


def min_filter(image: np.ndarray, kernel: int = 3, **_: Any) -> OpResult:
    k = _odd(kernel)
    pad = k // 2
    padded = _wrap_pad(image, pad)
    out = cv2.erode(padded, _kernel(k))
    out = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return OpResult(out, f"Minimum filter {k}x{k}.")


def max_filter(image: np.ndarray, kernel: int = 3, **_: Any) -> OpResult:
    k = _odd(kernel)
    pad = k // 2
    padded = _wrap_pad(image, pad)
    out = cv2.dilate(padded, _kernel(k))
    out = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return OpResult(out, f"Maximum filter {k}x{k}.")


def midpoint_filter(image: np.ndarray, kernel: int = 3, **_: Any) -> OpResult:
    k = _odd(kernel)
    pad = k // 2
    padded = _wrap_pad(image, pad)
    kernel_arr = _kernel(k)
    low = cv2.erode(padded, kernel_arr)
    high = cv2.dilate(padded, kernel_arr)
    out = ((low.astype(np.uint16) + high.astype(np.uint16)) // 2).astype(np.uint8)
    out = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return OpResult(out, f"Mid-point filter {k}x{k}: (min + max) / 2.")


def convolution(image: np.ndarray, kernel_name: str = "Rata-rata 3x3", **_: Any) -> OpResult:
    kernels = {
        "Rata-rata 3x3": np.ones((3, 3), np.float32) / 9.0,
        "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
        "Laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32),
        "Emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32),
        "Deteksi Tepi": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32),
    }
    kernel = kernels.get(kernel_name, kernels["Rata-rata 3x3"])
    gray = _as_gray(image).astype(np.float32)
    out = cv2.filter2D(gray, cv2.CV_32F, kernel)
    if kernel.sum() < 0.5:
        out = _display_float(out)
    else:
        out = _to_uint8(out)
    return OpResult(out, f"Konvolusi kernel: {kernel_name}.")


# ---------------------------------------------------------------------------
# Peningkatan mutu: domain frekuensi
# ---------------------------------------------------------------------------

def _distance_grid(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    return np.sqrt((y - cy) ** 2 + (x - cx) ** 2)


def _lowpass_mask(shape: tuple[int, int], kind: str, cutoff: float, order: int) -> np.ndarray:
    dist = _distance_grid(shape)
    cutoff = max(float(cutoff), 1e-6)
    if kind == "Ideal":
        return (dist <= cutoff).astype(np.float32)
    if kind == "Butterworth":
        return 1.0 / (1.0 + (dist / cutoff) ** (2 * int(order)))
    return np.exp(-(dist ** 2) / (2.0 * cutoff ** 2)).astype(np.float32)


def _apply_frequency_filter(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = _as_gray(image).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = spectrum * mask
    restored = np.fft.ifft2(np.fft.ifftshift(filtered))
    return _display_float(np.abs(restored))


def fft_spectrum(image: np.ndarray, **_: Any) -> OpResult:
    gray = _as_gray(image).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = 20.0 * np.log1p(np.abs(spectrum))
    return OpResult(_display_float(magnitude), "Spektrum FFT 2D (log magnitude).")


def lowpass_filter(
    image: np.ndarray,
    filter_type: str = "Gaussian",
    cutoff: float = 30.0,
    order: int = 2,
    **_: Any,
) -> OpResult:
    mask = _lowpass_mask(image.shape[:2], filter_type, cutoff, order)
    out = _apply_frequency_filter(image, mask)
    return OpResult(out, f"Low-pass {filter_type}, cutoff D0={cutoff:.1f}, order={order}.")


def highpass_filter(
    image: np.ndarray,
    filter_type: str = "Gaussian",
    cutoff: float = 30.0,
    order: int = 2,
    **_: Any,
) -> OpResult:
    mask = 1.0 - _lowpass_mask(image.shape[:2], filter_type, cutoff, order)
    out = _apply_frequency_filter(image, mask)
    return OpResult(out, f"High-pass {filter_type}, cutoff D0={cutoff:.1f}, order={order}.")


def bandpass_filter(
    image: np.ndarray,
    filter_type: str = "Gaussian",
    low_cutoff: float = 15.0,
    high_cutoff: float = 60.0,
    order: int = 2,
    **_: Any,
) -> OpResult:
    low, high = sorted((float(low_cutoff), float(high_cutoff)))
    low = max(low, 1e-6)
    high = max(high, low + 1e-6)
    dist = _distance_grid(image.shape[:2])
    if filter_type == "Ideal":
        mask = ((dist >= low) & (dist <= high)).astype(np.float32)
    elif filter_type == "Butterworth":
        lowpass_high = 1.0 / (1.0 + (dist / high) ** (2 * int(order)))
        highpass_low = 1.0 - 1.0 / (1.0 + (dist / low) ** (2 * int(order)))
        mask = lowpass_high * highpass_low
    else:
        lowpass_high = np.exp(-(dist ** 2) / (2.0 * high ** 2))
        highpass_low = 1.0 - np.exp(-(dist ** 2) / (2.0 * low ** 2))
        mask = lowpass_high * highpass_low
    out = _apply_frequency_filter(image, mask)
    return OpResult(out, f"Band-pass {filter_type}, D0={low:.1f}..{high:.1f}, order={order}.")


# ---------------------------------------------------------------------------
# Deteksi tepi
# ---------------------------------------------------------------------------

def sobel_edge(image: np.ndarray, **_: Any) -> OpResult:
    gray = _as_gray(image).astype(np.float32)
    out = _display_float(sobel(gray))
    return OpResult(out, "Deteksi tepi Sobel (first derivative).")


def prewitt_edge(image: np.ndarray, **_: Any) -> OpResult:
    gray = _as_gray(image).astype(np.float32)
    out = _display_float(prewitt(gray))
    return OpResult(out, "Deteksi tepi Prewitt (first derivative).")


def canny_edge(
    image: np.ndarray,
    threshold1: int = 100,
    threshold2: int = 200,
    aperture: int = 3,
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    out = cv2.Canny(gray, int(threshold1), int(threshold2), apertureSize=int(aperture))
    return OpResult(out, f"Canny threshold {threshold1}/{threshold2}, aperture {aperture}.")


# ---------------------------------------------------------------------------
# Morfologi grayscale
# ---------------------------------------------------------------------------

def _gray_morph(image: np.ndarray, op: int, kernel: int, iterations: int, shape: str) -> np.ndarray:
    gray = _as_gray(image)
    k = _kernel(kernel, shape)
    return cv2.morphologyEx(gray, op, k, iterations=max(1, int(iterations)))


def gray_erode(image: np.ndarray, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_ERODE, kernel, iterations, shape), "Erosi grayscale.")


def gray_dilate(image: np.ndarray, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_DILATE, kernel, iterations, shape), "Dilasi grayscale.")


def gray_opening(image: np.ndarray, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_OPEN, kernel, iterations, shape), "Opening grayscale.")


def gray_closing(image: np.ndarray, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_CLOSE, kernel, iterations, shape), "Closing grayscale.")


def morphological_gradient(image: np.ndarray, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_GRADIENT, kernel, iterations, shape), "Morphological gradient (dilasi - erosi).")


def top_hat(image: np.ndarray, kernel: int = 13, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_TOPHAT, kernel, iterations, shape), "Top hat / white hat.")


def black_hat(image: np.ndarray, kernel: int = 13, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return OpResult(_gray_morph(image, cv2.MORPH_BLACKHAT, kernel, iterations, shape), "Black hat.")


# ---------------------------------------------------------------------------
# Morfologi biner
# ---------------------------------------------------------------------------

def _binary_morph(
    image: np.ndarray,
    op: int,
    threshold_mode: str,
    threshold: float,
    invert: bool,
    kernel: int,
    iterations: int,
    shape: str,
) -> OpResult:
    binary, value = _binary_from(image, threshold_mode, threshold, invert)
    names = {
        cv2.MORPH_ERODE: "erosi",
        cv2.MORPH_DILATE: "dilasi",
        cv2.MORPH_OPEN: "opening",
        cv2.MORPH_CLOSE: "closing",
    }
    out = cv2.morphologyEx(
        binary, op, _kernel(kernel, shape), iterations=max(1, int(iterations))
    )
    return OpResult(
        out,
        f"Biner {names.get(op, 'morfologi')}: threshold={value:.1f}, "
        f"kernel={_odd(kernel)}x{_odd(kernel)}, iterasi={iterations}.",
    )


def binary_erode(image: np.ndarray, threshold_mode: str = "Otsu", threshold: float = 127, invert: bool = False, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return _binary_morph(image, cv2.MORPH_ERODE, threshold_mode, threshold, invert, kernel, iterations, shape)


def binary_dilate(image: np.ndarray, threshold_mode: str = "Otsu", threshold: float = 127, invert: bool = False, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return _binary_morph(image, cv2.MORPH_DILATE, threshold_mode, threshold, invert, kernel, iterations, shape)


def binary_opening(image: np.ndarray, threshold_mode: str = "Otsu", threshold: float = 127, invert: bool = False, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return _binary_morph(image, cv2.MORPH_OPEN, threshold_mode, threshold, invert, kernel, iterations, shape)


def binary_closing(image: np.ndarray, threshold_mode: str = "Otsu", threshold: float = 127, invert: bool = False, kernel: int = 3, iterations: int = 1, shape: str = "Rect", **_: Any) -> OpResult:
    return _binary_morph(image, cv2.MORPH_CLOSE, threshold_mode, threshold, invert, kernel, iterations, shape)


# ---------------------------------------------------------------------------
# Segmentasi
# ---------------------------------------------------------------------------

def _threshold_result(image: np.ndarray, binary: np.ndarray, mode: str, message: str) -> OpResult:
    return OpResult(_overlay_mask(image, binary, mode), message)


def otsu_threshold(image: np.ndarray, invert: bool = False, mode: str = "Overlay", **_: Any) -> OpResult:
    binary, value = _binary_from(image, "Otsu", 127, invert)
    return _threshold_result(image, binary, mode, f"Otsu threshold={value:.1f}.")


def manual_threshold(image: np.ndarray, threshold: int = 127, invert: bool = False, mode: str = "Overlay", **_: Any) -> OpResult:
    binary, value = _binary_from(image, "Manual", threshold, invert)
    return _threshold_result(image, binary, mode, f"Threshold manual={value:.1f}.")


def _renyi_entropy(probabilities: np.ndarray, alpha: float) -> float:
    p = probabilities[probabilities > 0]
    if p.size == 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-9:
        return float(-np.sum(p * np.log(p)))
    return float(np.log(np.sum(p ** alpha)) / (1.0 - alpha))


def _renyi_threshold(gray: np.ndarray, alpha: float) -> tuple[int, float]:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 127, 0.0
    best_t, best_score = 0, -np.inf
    for t in range(255):
        left, right = hist[: t + 1], hist[t + 1:]
        sl, sr = left.sum(), right.sum()
        if sl <= 0 or sr <= 0:
            continue
        score = _renyi_entropy(left / sl, alpha) + _renyi_entropy(right / sr, alpha)
        if score > best_score:
            best_t, best_score = t, score
    return best_t, float(best_score)


def renyi_threshold(image: np.ndarray, alpha: float = 0.5, invert: bool = False, mode: str = "Overlay", **_: Any) -> OpResult:
    gray = _as_gray(image)
    value, score = _renyi_threshold(gray, float(alpha))
    binary = (gray > value).astype(np.uint8) * 255
    if invert:
        binary = 255 - binary
    return _threshold_result(image, binary, mode, f"Renyi alpha={alpha:.2f}, threshold={value}, entropy={score:.3f}.")


def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 41,
    offset: float = 10.0,
    method: str = "Gaussian",
    invert: bool = False,
    mode: str = "Overlay",
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    limit = min(gray.shape)
    block = _odd(block_size)
    if limit >= 3:
        block = max(3, min(block, limit if limit % 2 == 1 else limit - 1))
    local = threshold_local(
        gray,
        block_size=block,
        offset=float(offset),
        method=method.lower(),
    )
    binary = (gray > local).astype(np.uint8) * 255
    if invert:
        binary = 255 - binary
    return _threshold_result(
        image, binary, mode,
        f"Adaptive {method} block={block}, offset={offset:.1f}.",
    )


def kmeans_segmentation(
    image: np.ndarray,
    k: int = 4,
    attempts: int = 10,
    max_dim: int = 512,
    **_: Any,
) -> OpResult:
    rgb = _as_rgb(image)
    small, scale = _resize_max(rgb, int(max_dim))
    data = small.reshape(-1, 3).astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )
    compactness, labels, centers = cv2.kmeans(
        data, int(k), None, criteria, int(attempts), cv2.KMEANS_PP_CENTERS
    )
    centers = np.clip(centers, 0, 255).astype(np.uint8)
    out_small = centers[labels.flatten()].reshape(small.shape)
    if scale < 1.0:
        out = cv2.resize(
            out_small, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        out = out_small
    return OpResult(out, f"K-Means k={k}, compactness={compactness:.2f}.")


def region_growing(
    image: np.ndarray,
    tolerance: int = 20,
    connectivity: str = "8",
    mode: str = "Overlay",
    seed: tuple[int, int] | None = None,
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    h, w = gray.shape
    if seed is None:
        sx, sy = w // 2, h // 2
    else:
        sx, sy = int(seed[0]), int(seed[1])
    sx, sy = min(max(sx, 0), w - 1), min(max(sy, 0), h - 1)
    target = int(gray[sy, sx])
    tolerance = max(0, int(tolerance))
    if str(connectivity) == "4":
        neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1))
    else:
        neighbours = (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        )
    visited = np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)
    queue = deque([(sx, sy)])
    visited[sy, sx] = True
    while queue:
        x, y = queue.popleft()
        if abs(int(gray[y, x]) - target) > tolerance:
            continue
        mask[y, x] = True
        for dx, dy in neighbours:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((nx, ny))
    return OpResult(
        _overlay_mask(image, mask, mode),
        f"Region growing seed=({sx},{sy}), target={target}, toleransi={tolerance}, piksel={int(mask.sum())}.",
    )


def watershed_segmentation(
    image: np.ndarray,
    min_distance: int = 20,
    mode: str = "Overlay",
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    gradient = sobel(gray)
    value = threshold_otsu(gray)
    binary = gray > value
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(
        distance,
        min_distance=max(1, int(min_distance)),
        labels=binary.astype(np.int32),
        exclude_border=False,
    )
    if coords.size == 0:
        coords = np.array([[gray.shape[0] // 2, gray.shape[1] // 2]])
    marker_mask = np.zeros(distance.shape, dtype=bool)
    marker_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(marker_mask)
    labels = sk_watershed(gradient, markers)
    if mode == "Boundaries":
        out = mark_boundaries(_as_rgb(image), labels, color=(1.0, 0.0, 0.0))
        out = _to_uint8(out * 255.0)
    elif mode == "Foreground":
        rgb = _as_rgb(image)
        out = np.zeros_like(rgb)
        out[labels > 0] = rgb[labels > 0]
    else:
        out = mark_boundaries(_as_rgb(image), labels, color=(1.0, 0.0, 0.0))
        out = _to_uint8(out * 255.0)
    return OpResult(out, f"Watershed, min_distance={min_distance}, region={int(labels.max())}.")


def active_contour_segmentation(
    image: np.ndarray,
    iterations: int = 250,
    alpha: float = 0.015,
    beta: float = 10.0,
    gamma: float = 0.001,
    mode: str = "Overlay",
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    small, scale = _resize_max(gray, 512)
    h, w = small.shape
    smooth = gaussian(small.astype(np.float32), sigma=3, preserve_range=True)
    radius = 0.35 * min(h, w)
    cy, cx = h / 2.0, w / 2.0
    s = np.linspace(0, 2 * np.pi, 400)
    initial = np.column_stack((cy + radius * np.sin(s), cx + radius * np.cos(s)))
    snake = active_contour(
        smooth,
        initial,
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        max_num_iter=max(1, int(iterations)),
        max_px_move=1.0,
        boundary_condition="periodic",
    )
    snake[:, 0] = np.clip(snake[:, 0], 0, h - 1)
    snake[:, 1] = np.clip(snake[:, 1], 0, w - 1)
    mask_small = polygon2mask((h, w), snake)
    if scale < 1.0:
        mask = cv2.resize(
            mask_small.astype(np.uint8),
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    else:
        mask = mask_small
    return OpResult(
        _overlay_mask(image, mask, mode),
        f"Active contour/snake, iterasi={iterations}, alpha={alpha}, beta={beta}, gamma={gamma}.",
    )


# ---------------------------------------------------------------------------
# Fitur & analisis objek
# ---------------------------------------------------------------------------

def _label_binary(binary: np.ndarray, connectivity: str) -> np.ndarray:
    return sk_label(binary, connectivity=1 if str(connectivity) == "4" else 2)


def labelling_objects(
    image: np.ndarray,
    min_area: int = 50,
    invert: bool = False,
    draw: str = "Boxes & Label",
    connectivity: str = "8",
    **_: Any,
) -> OpResult:
    binary, value = _binary_from(image, "Otsu", 127, invert)
    labeled = _label_binary(binary > 0, connectivity)
    props = [p for p in regionprops(labeled) if p.area >= int(min_area)]
    out = _as_rgb(image).copy()
    for p in props:
        minr, minc, maxr, maxc = p.bbox
        if draw in ("Boxes", "Boxes & Label"):
            cv2.rectangle(out, (int(minc), int(minr)), (int(maxc), int(maxr)), (255, 40, 40), 2)
        if draw in ("Labels", "Boxes & Label"):
            cy, cx = map(int, p.centroid)
            cv2.putText(
                out, str(p.label), (cx + 3, cy - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA,
            )
    return OpResult(
        out,
        f"Labelling: {len(props)} objek (area >= {min_area}), threshold={value:.1f}.",
    )


def count_coins(
    image: np.ndarray,
    min_area: int = 100,
    bins: int = 3,
    invert: bool = False,
    **_: Any,
) -> OpResult:
    binary, value = _binary_from(image, "Otsu", 127, invert)
    labeled = sk_label(binary > 0, connectivity=2)
    props = [p for p in regionprops(labeled) if p.area >= int(min_area)]
    areas = np.array([p.area for p in props], dtype=np.float64)
    out = _as_rgb(image).copy()
    if areas.size == 0:
        return OpResult(out, f"Tidak ada objek dengan area >= {min_area}.")
    bins = max(1, min(int(bins), areas.size))
    counts, edges = np.histogram(areas, bins=bins)
    for p in props:
        minr, minc, maxr, maxc = p.bbox
        cv2.rectangle(out, (int(minc), int(minr)), (int(maxc), int(maxr)), (255, 40, 40), 2)
        index = int(np.clip(np.digitize(p.area, edges[1:-1]), 0, bins - 1))
        cv2.putText(
            out, f"U{index + 1}", (int(minc), max(int(minr) - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA,
        )
    lines = [f"Total koin: {len(props)} (threshold Otsu={value:.1f})."]
    for i in range(bins):
        lines.append(
            f"Ukuran {i + 1}: {counts[i]} objek, area {edges[i]:.0f}-{edges[i + 1]:.0f} px."
        )
    return OpResult(out, "\n".join(lines))


def text_characters(
    image: np.ndarray,
    min_area: int = 10,
    dark_text: bool = True,
    draw: bool = True,
    save_crops: bool = False,
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    value = threshold_otsu(gray)
    binary = (gray < value) if dark_text else (gray > value)
    labeled = sk_label(binary, connectivity=2)
    props = [p for p in regionprops(labeled) if p.area >= int(min_area)]
    props.sort(key=lambda p: (round(p.centroid[0] / 10.0), p.centroid[1]))
    out = _as_rgb(image).copy()
    saved = 0
    folder = output_dir() / "characters"
    for index, p in enumerate(props, start=1):
        minr, minc, maxr, maxc = p.bbox
        if draw:
            cv2.rectangle(out, (int(minc), int(minr)), (int(maxc), int(maxr)), (255, 40, 40), 1)
            cv2.putText(
                out, str(index), (int(minc), max(int(minr) - 2, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA,
            )
        if save_crops:
            crop = _as_rgb(image)[minr:maxr, minc:maxc]
            if crop.size:
                save_image(folder / f"char_{index:03d}.png", crop)
                saved += 1
    message = f"Karakter: {len(props)} objek (area >= {min_area}), threshold={value:.1f}."
    if save_crops:
        message += f" Disimpan {saved} crop di {folder}."
    return OpResult(out, message)


def hough_line(
    image: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    threshold: int = 120,
    rho: float = 1.0,
    theta_deg: float = 1.0,
    max_lines: int = 50,
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    edges = cv2.Canny(gray, int(canny_low), int(canny_high))
    lines = cv2.HoughLines(
        edges,
        float(rho),
        float(np.deg2rad(theta_deg)),
        int(threshold),
    )
    out = _as_rgb(image).copy()
    count = 0
    if lines is not None:
        for line in lines[: int(max_lines)]:
            rho_v, theta = line[0]
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho_v, b * rho_v
            x1, y1 = int(x0 + 2000 * -b), int(y0 + 2000 * a)
            x2, y2 = int(x0 - 2000 * -b), int(y0 - 2000 * a)
            cv2.line(out, (x1, y1), (x2, y2), (255, 40, 40), 2)
            count += 1
    return OpResult(out, f"Hough Line: {count} garis, threshold={threshold}, rho={rho}, theta={theta_deg} derajat.")


def hough_circle(
    image: np.ndarray,
    dp: float = 1.0,
    min_dist: int = 30,
    param1: int = 100,
    param2: int = 35,
    min_radius: int = 10,
    max_radius: int = 150,
    blur: int = 9,
    **_: Any,
) -> OpResult:
    gray = _as_gray(image)
    k = _odd(blur)
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=float(dp),
        minDist=max(1, int(min_dist)),
        param1=int(param1),
        param2=int(param2),
        minRadius=max(0, int(min_radius)),
        maxRadius=max(int(min_radius) + 1, int(max_radius)),
    )
    out = _as_rgb(image).copy()
    count = 0
    if circles is not None:
        for x, y, r in np.round(circles[0, :]).astype(int):
            cv2.circle(out, (int(x), int(y)), int(r), (0, 220, 0), 2)
            cv2.circle(out, (int(x), int(y)), 2, (255, 0, 0), 3)
            count += 1
    return OpResult(
        out,
        f"Hough Circle: {count} lingkaran, dp={dp}, minDist={min_dist}, param2={param2}, radius={min_radius}-{max_radius}.",
    )
