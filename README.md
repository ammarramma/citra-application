# CitraLab

Aplikasi desktop pengolahan citra digital untuk merangkum materi praktikum dari
awal semester sampai **Hough Circle**. Aplikasi dibuat dengan PySide6 dan
menggunakan OpenCV, scikit-image, SciPy, NumPy, Matplotlib, dan Pillow.

Fokus versi ini adalah **fitur**, bukan tampilan. Semua operasi utama dapat
dijalankan, dikombinasikan, dibandingkan dengan citra asli, di-undo, dan
disimpan.

## Menjalankan

Dari folder `last-project/`:

```bash
./run.sh
```

atau langsung:

```bash
../.venv/bin/python app.py
```

Jika `.venv` belum ada:

```bash
python3 -m venv ../.venv
../.venv/bin/pip install -r requirements.txt
```

## Cara memakai

1. Klik **Buka Folder** dan pilih `dataset/`, atau **Buka Gambar** untuk satu file.
2. Pilih gambar di panel kiri.
3. Pilih operasi di panel kanan.
4. Atur parameter, lalu klik **Terapkan**.
5. Centang **Terapkan ke hasil sebelumnya** jika ingin merangkai operasi.
6. Gunakan **Undo** / **Reset**, **Histogram**, dan **Simpan Hasil** sesuai kebutuhan.

Untuk **Region Growing**, klik citra asli untuk memilih seed. Jika tidak diklik,
seed memakai titik tengah citra. Operasi ini selalu memakai citra asli sebagai
input agar posisi seed tetap sesuai.

## Cakupan materi

### Dasar & Transformasi
- Konversi grayscale
- Resize / zoom / scale (Linear, Area, Cubic, Nearest)
- Rotasi
- Translasi
- Shearing
- Normalisasi min-max

### Peningkatan Mutu
- Brightness
- Image inverse / negatif
- Gamma / power law
- Gaussian blur
- Mean, median, midpoint, minimum, maximum filter
- Konvolusi kernel (rata-rata, sharpen, Laplacian, emboss, deteksi tepi)
- FFT 2D dan spektrum
- Low-pass, high-pass, band-pass (Ideal, Butterworth, Gaussian)

### Deteksi Tepi
- Sobel
- Prewitt
- Canny

### Morfologi
- Erosi, dilasi, opening, closing grayscale
- Morphological gradient
- Top hat / white hat
- Black hat
- Erosi, dilasi, opening, closing biner

### Segmentasi
- Otsu thresholding
- Threshold manual
- Renyi entropy thresholding
- Adaptive thresholding
- K-Means clustering
- Region growing
- Watershed
- Active contour / snake

### Fitur & Analisis Objek
- Labelling / connected components dan regionprops
- Filter area minimum
- Hitung koin per ukuran
- Pemisahan karakter teks
- Hough Line
- Hough Circle

## Struktur

```
last-project/
├── app.py                 # entry point
├── core/
│   ├── image_io.py        # baca/tulis citra, termasuk DICOM
│   ├── operations.py      # implementasi semua operasi
│   └── registry.py        # katalog operasi + parameter untuk UI
├── ui/
│   ├── image_view.py      # tampilan citra, zoom, seed
│   └── main_window.py     # jendela utama
├── dataset/               # contoh citra
├── output/                # hasil simpan dan crop karakter
├── requirements.txt
├── run.sh
└── README.md
```

## Catatan

- Citra internal berupa array NumPy `uint8`: grayscale `(H, W)` atau RGB `(H, W, 3)`.
- File DICOM (`.dcm`) dapat dibuka jika `pydicom` tersedia.
- Crop karakter dari operasi **Pemisahan Karakter Teks** disimpan di
  `output/characters/` jika opsi tersebut dicentang.
- Proses berat dijalankan di worker thread agar UI tetap responsif.
