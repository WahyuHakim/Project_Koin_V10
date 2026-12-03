# -*- coding: utf-8 -*-
"""
sistem_koin_dunia.py
====================
Deteksi, penghitungan, dan estimasi nilai Koin Rupiah Indonesia (IDR).
100% Murni Pengolahan Citra Digital (OpenCV).

Pipeline OpenCV:
  1. Estimasi warna/permukaan alas di ruang warna CIE Lab (mode histogram dari tepi + sudut,
     lalu fit bidang linear agar tahan gradasi cahaya / lipatan kain / serat kayu).
  2. Foreground = jarak Lab terhadap permukaan alas, dengan ambang adaptif (Otsu + noise alas).
  3. Isi lubang HANYA jika lubangnya cembung (kilau/relief di dalam koin). Celah di antara
     koin-koin yang bersentuhan berbentuk cekung sehingga TIDAK diisi -> tidak ada koin hantu.
  4. Distance Transform -> puncak lokal -> NMS berbasis radius (1 koin = 1 puncak).
  5. Watershed dengan marker besar (lingkaran dalam koin) memisahkan koin yang bersentuhan.
  6. cv2.fitEllipse pada busur luar yang bebas (titik potong watershed dibuang), fallback momen.
  7. Validasi (soliditas, rasio sumbu, ukuran) + dedup tumpang tindih -> 1 koin = tepat 1 elips.

Pecahan Koin Rupiah yang dikenali:
  - Rp 100   (aluminium/perak, diameter 23.0 mm)
  - Rp 200   (aluminium/perak, diameter 25.0 mm)
  - Rp 500 Perak  (aluminium/perak, diameter 27.0 mm)
  - Rp 500 Kuningan (kuning emas, diameter 27.0 mm)
  - Rp 1000  (nikel/baja angklung, diameter 24.15 mm)

Endpoint:
  /            -> halaman HTML frontend
  /api/detect  -> deteksi koin (POST)
  /api/health  -> status server (GET)
  /health      -> alias cepat status server (GET)
  /status      -> alias cepat status server (GET)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import json
import math
import base64
import io
import numpy as np
from collections import Counter

try:
    from flask import Flask, request, jsonify, send_from_directory, make_response
    try:
        from flask_cors import CORS
    except ImportError:
        CORS = None
    FLASK_AVAILABLE = True
except ImportError:
    CORS = None
    FLASK_AVAILABLE = False

# Cek ketersediaan rembg (opsional) dengan cache sesi global
try:
    from rembg import remove as rembg_remove, new_session as rembg_new_session
    REMBG_AVAILABLE = True
except ImportError:
    rembg_remove = None
    rembg_new_session = None
    REMBG_AVAILABLE = False

_REMBG_SESSION = None
_REMBG_SESSION_INIT = False


# ========================================================================================
# KATALOG KOIN RUPIAH INDONESIA
# ========================================================================================
KATALOG_KOIN = {
    "IDR_100":        {"nominal": 100,  "simbol": "Rp ", "diameter_mm": 23.0,  "warna": "perak",    "label": "Rp 100"},
    "IDR_200":        {"nominal": 200,  "simbol": "Rp ", "diameter_mm": 25.0,  "warna": "perak",    "label": "Rp 200"},
    "IDR_500_PERAK":  {"nominal": 500,  "simbol": "Rp ", "diameter_mm": 27.0,  "warna": "perak",    "label": "Rp 500"},
    "IDR_500_KUNING": {"nominal": 500,  "simbol": "Rp ", "diameter_mm": 27.0,  "warna": "kuningan", "label": "Rp 500 (Kuningan)"},
    "IDR_1000":       {"nominal": 1000, "simbol": "Rp ", "diameter_mm": 24.15, "warna": "perak",    "label": "Rp 1000"},
}


# ========================================================================================
# KONSTANTA PROSES OPENCV
# ========================================================================================
PANJANG_PROSES = 900                                       # sisi terpanjang gambar saat diproses
BOBOT_LAB = np.array([0.85, 1.0, 1.0], dtype=np.float32)  # bobot jarak (L, a, b)
RADIUS_LATAR = 24.0                                        # radius klaster warna alas (satuan Lab)


# ========================================================================================
# UTILITAS UMUM
# ========================================================================================
def _ganjil(n, minimum=3):
    n = int(round(n))
    n = max(minimum, n)
    return n if n % 2 == 1 else n + 1


def _kernel_elips(ukuran):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran, ukuran))


def _normalisasi_sudut(rad):
    """Normalisasi sudut elips ke rentang [-pi/2, pi/2) (elips simetris 180 derajat)."""
    return (rad + math.pi / 2.0) % math.pi - math.pi / 2.0


def _ke_int(nilai, default):
    try:
        return int(float(nilai))
    except Exception:
        return default


def _ke_bool(nilai, default=False):
    """Parse boolean dari form/JSON: 'true'/'1'/True -> True."""
    if isinstance(nilai, bool):
        return nilai
    if isinstance(nilai, str):
        return nilai.lower() in ("true", "1", "yes")
    return default


def _param_elips(ex, ey, a1, a2, sudut_deg):
    """
    Konversi keluaran cv2.fitEllipse (panjang sumbu penuh a1, a2 + sudut derajat) ke
    (cx, cy, rx, ry, sudut_rad) dengan rx = setengah sumbu PANJANG.
    """
    if a1 >= a2:
        rx, ry, sud = a1 / 2.0, a2 / 2.0, math.radians(sudut_deg)
    else:
        rx, ry, sud = a2 / 2.0, a1 / 2.0, math.radians(sudut_deg + 90.0)
    return float(ex), float(ey), float(rx), float(ry), _normalisasi_sudut(sud)


def _elips_dari_momen(m):
    """Elips ekuivalen dari momen kontur (fallback bila fitEllipse tidak masuk akal)."""
    if m["m00"] <= 1e-6:
        return None
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    mu20 = m["mu20"] / m["m00"]
    mu02 = m["mu02"] / m["m00"]
    mu11 = m["mu11"] / m["m00"]
    akar = math.sqrt(max(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2, 0.0))
    l1 = (mu20 + mu02) / 2.0 + akar
    l2 = (mu20 + mu02) / 2.0 - akar
    rx = 2.0 * math.sqrt(max(l1, 1e-6))
    ry = 2.0 * math.sqrt(max(l2, 1e-6))
    sudut = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    return float(cx), float(cy), float(rx), float(ry), _normalisasi_sudut(sudut)


def elips_ke_kanvas(cx, cy, rx, ry, angle, sx, sy):
    """
    Transformasi elips (rx, ry, angle) di bawah penskalaan anisotropik diag(sx, sy).
    Hasilnya tetap elips yang tepat (sumbu = nilai singular, rotasi = vektor singular kiri),
    sehingga overlay di kanvas frontend tetap pas walau gambar diregangkan.
    """
    c, s = math.cos(angle), math.sin(angle)
    m = np.array([[c * rx, -s * ry], [s * rx, c * ry]], dtype=np.float64)
    ms = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64) @ m
    u, sv, _ = np.linalg.svd(ms)
    rx_n, ry_n = float(sv[0]), float(sv[1])
    ang_n = _normalisasi_sudut(math.atan2(u[1, 0], u[0, 0]))
    return cx * sx, cy * sy, rx_n, ry_n, ang_n


def _raster_elips(e, x_min, y_min, f, ukuran):
    m = np.zeros(ukuran, dtype=np.uint8)
    pusat = (int(round((e["cx"] - x_min) / f)), int(round((e["cy"] - y_min) / f)))
    sumbu = (max(1, int(round(e["rx"] / f))), max(1, int(round(e["ry"] / f))))
    cv2.ellipse(m, pusat, sumbu, math.degrees(e["angle"]), 0, 360, 1, -1)
    return m


def fraksi_tumpang_tindih(e1, e2):
    """Luas irisan dua elips dibagi luas elips yang lebih kecil (0..1)."""
    if math.hypot(e1["cx"] - e2["cx"], e1["cy"] - e2["cy"]) >= e1["rx"] + e2["rx"]:
        return 0.0
    x_min = int(math.floor(min(e1["cx"] - e1["rx"], e2["cx"] - e2["rx"]))) - 1
    y_min = int(math.floor(min(e1["cy"] - e1["rx"], e2["cy"] - e2["rx"]))) - 1
    x_max = int(math.ceil(max(e1["cx"] + e1["rx"], e2["cx"] + e2["rx"]))) + 1
    y_max = int(math.ceil(max(e1["cy"] + e1["rx"], e2["cy"] + e2["rx"]))) + 1
    lebar = x_max - x_min + 1
    tinggi = y_max - y_min + 1
    if lebar <= 0 or tinggi <= 0:
        return 0.0
    f = max(1.0, max(lebar, tinggi) / 400.0)
    ukuran = (int(math.ceil(tinggi / f)) + 1, int(math.ceil(lebar / f)) + 1)
    m1 = _raster_elips(e1, x_min, y_min, f, ukuran)
    m2 = _raster_elips(e2, x_min, y_min, f, ukuran)
    a1 = int(np.count_nonzero(m1))
    a2 = int(np.count_nonzero(m2))
    if a1 == 0 or a2 == 0:
        return 0.0
    irisan = int(np.count_nonzero(m1 & m2))
    return irisan / float(min(a1, a2))


def urutkan_baca(daftar):
    """Urutkan koin per baris (atas ke bawah) lalu kiri ke kanan."""
    if not daftar:
        return daftar
    tinggi_baris = max(1.0, 1.8 * float(np.median([c["ry"] for c in daftar])))
    return sorted(daftar, key=lambda c: (int(round(c["cy"] / tinggi_baris)), c["cx"]))


def _laporan_kosong(engine):
    return {
        "total_semua_koin": 0,
        "berhasil_diklasifikasi": 0,
        "tidak_terklasifikasi": 0,
        "total_estimasi_idr": 0,
        "engine_digunakan": engine,
        "rincian_per_jenis": {},
        "daftar_koin": [],
        "pipeline_images": {},
    }


# ========================================================================================
# PREPROCESSING: PNG TRANSPARAN, REMBG + FALLBACK GRABCUT OPENCV, CLAHE & BILATERAL
# ========================================================================================
def _handle_alpha_channel(img_raw):
    """Jika gambar punya alpha channel, timpa area transparan jadi hitam pekat."""
    if img_raw is None:
        return None
    if img_raw.ndim == 3 and img_raw.shape[2] == 4:
        alpha = img_raw[:, :, 3].astype(np.float32) / 255.0
        bgr = img_raw[:, :, :3].astype(np.float32)
        for c in range(3):
            bgr[:, :, c] *= alpha
        return bgr.astype(np.uint8)
    return img_raw


def _get_rembg_session():
    """Cache global sesi rembg ('u2netp' ringan) agar model tidak di-load ulang tiap deteksi."""
    global _REMBG_SESSION, _REMBG_SESSION_INIT
    if _REMBG_SESSION_INIT:
        return _REMBG_SESSION
    _REMBG_SESSION_INIT = True
    if not REMBG_AVAILABLE or rembg_new_session is None:
        return None
    try:
        _REMBG_SESSION = rembg_new_session("u2netp")
    except Exception:
        try:
            _REMBG_SESSION = rembg_new_session()
        except Exception:
            _REMBG_SESSION = None
    return _REMBG_SESSION


def _refine_bg_alpha_mask(mask_u8):
    """
    Haluskan alpha mask (7x7 close + hole filling penuh + 5x5 dilate) HANYA untuk menjaga
    piksel koin saat membersihkan latar luar jadi putih, bukan untuk mengukur jari-jari koin.
    """
    m = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, _kernel_elips(7))
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = cv2.bitwise_not(padded)
    _, label, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    luar = int(label[0, 0])
    filled = m.copy()
    filled[label[1:-1, 1:-1] != luar] = 255
    return cv2.dilate(filled, _kernel_elips(5))


def _remove_bg_opencv_fallback(img_bgr):
    """
    Hapus latar belakang cepat murni OpenCV (< 1.5 detik):
    downscale maks 400px -> estimasi warna latar Lab + GrabCut cepat (2 iter) + close/floodfill
    -> latar luar dibersihkan menjadi putih bersih (255, 255, 255). Return (out_bgr, True, mask_full).
    """
    try:
        h, w = img_bgr.shape[:2]
        proxy_max = 400.0
        sc = min(proxy_max / float(max(h, w)), 1.0)
        pw, ph = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
        small = cv2.resize(img_bgr, (pw, ph), interpolation=cv2.INTER_AREA)

        lab_small = konversi_lab_cie(small)
        model = estimasi_model_latar(lab_small)
        fg_rough, _ = buat_mask_foreground(lab_small, model, 58)
        fg_rough = bersihkan_mask(fg_rough)

        # Inisialisasi mask GrabCut berbasis alas Lab + strip tepi luar
        gc_mask = np.full((ph, pw), cv2.GC_PR_BGD, dtype=np.uint8)
        pad = max(2, int(min(pw, ph) * 0.02))
        gc_mask[:pad, :] = cv2.GC_BGD
        gc_mask[ph - pad:, :] = cv2.GC_BGD
        gc_mask[:, :pad] = cv2.GC_BGD
        gc_mask[:, pw - pad:] = cv2.GC_BGD

        gc_mask[fg_rough > 0] = cv2.GC_PR_FGD
        sure_fg = cv2.erode(fg_rough, _kernel_elips(_ganjil(min(pw, ph) * 0.03)))
        gc_mask[sure_fg > 0] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        if np.any(gc_mask == cv2.GC_FGD) or np.any(gc_mask == cv2.GC_PR_FGD):
            cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
            mask_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        else:
            mask_small = fg_rough

        mask_small = cv2.bitwise_or(mask_small, sure_fg)
        mask_small = _refine_bg_alpha_mask(mask_small)
        mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.GaussianBlur(mask_full.astype(np.float32) / 255.0, (5, 5), 0)
        out = np.clip(
            img_bgr.astype(np.float32) * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None]),
            0.0, 255.0
        ).astype(np.uint8)
        mask_bin = (mask_full > 127).astype(np.uint8) * 255
        return out, True, mask_bin
    except Exception:
        full_ones = np.full(img_bgr.shape[:2], 255, dtype=np.uint8)
        return img_bgr, False, full_ones


def _apply_rembg(img_bgr):
    """
    Jalur utama Hapus Background cepat (< 1.5 detik) berbasis OpenCV murni tanpa bottleneck rembg berat.
    Mengembalikan (cleaned_bgr, success, fg_mask_u8).
    """
    return _remove_bg_opencv_fallback(img_bgr)


def _apply_clahe(img_bgr, clip_limit=2.2):
    """Terapkan CLAHE pada channel L (CIE Lab) untuk meredam kilau logam (anti-glare)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def auto_enhance_low_light(img_bgr):
    """
    AUTO LOW-LIGHT & WHITE BALANCE CORRECTION:
    Aktif otomatis hanya jika foto tergolong gelap (mean_L Lab < 105):
      a) Gray-World White Balance ringan (terutama bila channel merah dominan > 1.18x G/B).
      b) Adaptive Gamma Correction menuju target kecerahan ~135 (gamma 0.42..0.85).
      c) CLAHE halus pada channel L (clipLimit=2.0) agar ukiran tetap tajam.
    Foto terang normal (mean_L >= 105) dilewati 100% alami.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr, False
    lab_init = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    mean_L = float(np.mean(lab_init[:, :, 0]))
    if mean_L >= 105.0:
        return img_bgr, False

    out = img_bgr.astype(np.float32)
    mean_b = float(np.mean(out[:, :, 0]))
    mean_g = float(np.mean(out[:, :, 1]))
    mean_r = float(np.mean(out[:, :, 2]))

    # a) Gray-World White Balance ringan bila merah terlalu dominan / pencahayaan hangat gelap
    if mean_r > max(mean_g, 1.0) * 1.18 or mean_r > max(mean_b, 1.0) * 1.18:
        gray_avg = (mean_b + mean_g + mean_r) / 3.0
        g_b = float(np.clip(gray_avg / max(mean_b, 1.0), 0.72, 1.38))
        g_g = float(np.clip(gray_avg / max(mean_g, 1.0), 0.72, 1.38))
        g_r = float(np.clip(gray_avg / max(mean_r, 1.0), 0.72, 1.38))
        out[:, :, 0] *= g_b
        out[:, :, 1] *= g_g
        out[:, :, 2] *= g_r
    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)

    # b) Adaptive Gamma Correction menuju kecerahan target ~135 (gamma dibatasi 0.42..0.85)
    mean_L_cur = max(12.0, float(np.mean(cv2.cvtColor(out_u8, cv2.COLOR_BGR2LAB)[:, :, 0])))
    if mean_L_cur < 135.0:
        raw_gamma = math.log(135.0 / 255.0) / math.log(mean_L_cur / 255.0)
        gamma = float(np.clip(raw_gamma, 0.42, 0.85))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out_u8 = cv2.LUT(out_u8, lut)

    # c) CLAHE halus pada channel L (clipLimit=2.0)
    out_u8 = _apply_clahe(out_u8, clip_limit=2.0)
    return out_u8, True


def _extract_edge_gray(img_bgr, use_clahe=False):
    """
    Siapkan citra grayscale ter-filter untuk deteksi tepi:
    Lab -> L-channel -> CLAHE (penuh atau ringan untuk menjaga ketajaman tepi koin perak)
    -> BilateralFilter(d=9, sigmaColor=75, sigmaSpace=75).
    """
    lab_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab_u8[:, :, 0]
    clip = 2.4 if use_clahe else 1.6
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    gray_bilat = cv2.bilateralFilter(l_eq, d=9, sigmaColor=75, sigmaSpace=75)
    return gray_bilat, l_ch


def _auto_canny_edges(gray_bilat):
    """Peta tepi Canny otomatis berbasis median yang tahan latar sangat terang/gelap."""
    med = float(np.median(gray_bilat))
    v_norm = float(np.clip(med, 55.0, 145.0))
    c_lo = int(np.clip(round(0.42 * v_norm), 22, 58))
    c_hi = int(np.clip(round(1.02 * v_norm), max(c_lo * 2 + 8, 68), 145))
    return cv2.Canny(gray_bilat, c_lo, c_hi), c_hi


# ========================================================================================
# UTILITAS X-RAY: Encode gambar pipeline ke base64 JPEG (maks lebar 600px)
# ========================================================================================
def _encode_pipeline_image(img, max_width=600):
    """Encode gambar (grayscale atau BGR) ke base64 JPEG string yang ringan."""
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        new_w = max_width
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 74])
    if not ok:
        return None
    return base64.b64encode(buf).decode("ascii")


# ========================================================================================
# 1. ESTIMASI ALAS (CIE Lab)
# ========================================================================================
def konversi_lab_cie(bgr_uint8):
    """BGR uint8 -> Lab skala CIE sebenarnya (L 0..100, a/b sekitar -128..127)."""
    lab = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def jarak_lab(lab, ref):
    """Jarak warna Lab berbobot (L sedikit diredam agar tahan perbedaan pencahayaan)."""
    selisih = (lab - ref) * BOBOT_LAB
    return np.sqrt(np.sum(selisih * selisih, axis=-1))


def _mode_warna(pix):
    """Warna dominan (mode) dari kumpulan piksel Lab lewat histogram 3D terkuantisasi + mean-shift ringan."""
    q = np.floor((pix + np.array([0.0, 128.0, 128.0], dtype=np.float32)) / 8.0).astype(np.int32)
    q = np.clip(q, 0, 40)
    kunci = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    nilai, hitung = np.unique(kunci, return_counts=True)
    kunci_top = nilai[int(np.argmax(hitung))]
    pusat = np.median(pix[kunci == kunci_top], axis=0)
    for _ in range(4):
        d = jarak_lab(pix, pusat)
        anggota = d <= 14.0
        if np.count_nonzero(anggota) < 10:
            break
        pusat_baru = np.median(pix[anggota], axis=0)
        if np.allclose(pusat_baru, pusat, atol=0.05):
            pusat = pusat_baru
            break
        pusat = pusat_baru
    return pusat.astype(np.float32)


def kumpulkan_sampel_latar(lab):
    """
    Ambil piksel dari strip tepi gambar + 4 patch sudut (dijarangkan).
    Patch sudut penting untuk foto close-up: tepi bisa penuh koin, tapi sudut biasanya masih alas.
    """
    h, w = lab.shape[:2]
    sisi = min(h, w)
    tebal = max(1, min(max(3, int(sisi * 0.012)), h // 4, w // 4))
    sudut = max(tebal * 2, int(sisi * 0.10))
    sudut = max(1, min(sudut, h // 2, w // 2))

    m_tepi = np.zeros((h, w), dtype=bool)
    m_tepi[:tebal, :] = True
    m_tepi[h - tebal:, :] = True
    m_tepi[:, :tebal] = True
    m_tepi[:, w - tebal:] = True

    m_sudut = np.zeros((h, w), dtype=bool)
    m_sudut[:sudut, :sudut] = True
    m_sudut[:sudut, w - sudut:] = True
    m_sudut[h - sudut:, :sudut] = True
    m_sudut[h - sudut:, w - sudut:] = True
    grid = np.zeros((h, w), dtype=bool)
    grid[::2, ::2] = True
    m_sudut &= grid
    m_sudut &= ~m_tepi

    ys_t, xs_t = np.nonzero(m_tepi)
    ys_s, xs_s = np.nonzero(m_sudut)
    xs = np.concatenate([xs_t, xs_s])
    ys = np.concatenate([ys_t, ys_s])
    pix = lab[ys, xs].astype(np.float32)
    is_sudut = np.concatenate([np.zeros(len(xs_t), dtype=bool), np.ones(len(xs_s), dtype=bool)])
    return pix, xs, ys, is_sudut


def estimasi_model_latar(lab):
    """
    Estimasi model alas: warna pusat, noise, dan permukaan (bidang linear Lab) seukuran gambar.
    Beberapa kandidat mode dinilai dari porsi di tepi + (lebih berat) di sudut, lalu dipilih
    yang paling mirip alas. Ini mencegah koin besar di tepi dikira alas pada foto close-up.
    """
    h, w = lab.shape[:2]
    pix, xs, ys, is_sudut = kumpulkan_sampel_latar(lab)
    total = len(pix)
    n_tepi = max(1, int(np.count_nonzero(~is_sudut)))
    n_sudut = max(1, int(np.count_nonzero(is_sudut)))

    sisa = np.ones(total, dtype=bool)
    terbaik = None
    for _ in range(3):
        if np.count_nonzero(sisa) < max(30, int(0.05 * total)):
            break
        pusat = _mode_warna(pix[sisa])
        d = jarak_lab(pix, pusat)
        anggota = d <= RADIUS_LATAR
        frak_tepi = np.count_nonzero(anggota & ~is_sudut) / float(n_tepi)
        frak_sudut = np.count_nonzero(anggota & is_sudut) / float(n_sudut)
        skor = frak_tepi + 2.5 * frak_sudut
        if terbaik is None or skor > terbaik[0]:
            terbaik = (skor, pusat, anggota)
        sisa &= ~anggota

    if terbaik is None:
        pusat = np.median(pix, axis=0).astype(np.float32)
        terbaik = (0.0, pusat, jarak_lab(pix, pusat) <= RADIUS_LATAR)

    _, pusat, anggota = terbaik
    if np.count_nonzero(anggota) < 10:
        anggota = np.ones(total, dtype=bool)

    # Permukaan alas: default konstan; ganti bidang linear bila sampel cukup tersebar & masuk akal.
    permukaan = np.empty((h, w, 3), dtype=np.float32)
    permukaan[:, :] = pusat

    xa = xs[anggota].astype(np.float32) / max(w - 1, 1)
    ya = ys[anggota].astype(np.float32) / max(h - 1, 1)
    if xa.size >= 200 and float(xa.std()) >= 0.15 and float(ya.std()) >= 0.15:
        a_mat = np.stack([np.ones_like(xa), xa, ya], axis=1)
        pa = pix[anggota]
        koef = np.linalg.lstsq(a_mat, pa, rcond=None)[0]
        res = np.sqrt(np.sum(((pa - a_mat @ koef) * BOBOT_LAB) ** 2, axis=1))
        pakai = res <= max(5.0, 2.5 * float(np.std(res)))
        if np.count_nonzero(pakai) >= 100:
            koef = np.linalg.lstsq(a_mat[pakai], pa[pakai], rcond=None)[0]
        gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        kand = koef[0][None, None, :] + gx * koef[1][None, None, :] + gy * koef[2][None, None, :]
        dev = np.abs(kand - pusat[None, None, :])
        if dev[..., 0].max() <= 28.0 and dev[..., 1].max() <= 16.0 and dev[..., 2].max() <= 16.0:
            permukaan = kand.astype(np.float32)

    ref = permukaan[ys[anggota], xs[anggota]]
    d_ang = jarak_lab(pix[anggota], ref)
    noise = float(np.percentile(d_ang, 90)) if d_ang.size >= 10 else 4.0
    return {"pusat": pusat, "permukaan": permukaan, "noise": noise}


# ========================================================================================
# 2. MASK FOREGROUND
# ========================================================================================
def buat_mask_foreground(lab, model, sensitivitas):
    diff = jarak_lab(lab, model["permukaan"])
    d8 = np.clip(diff * 2.0, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = float(otsu) / 2.0

    thr_noise = float(np.clip(1.3 * model["noise"] + 4.0, 9.0, 40.0))
    thr = float(np.clip(0.65 * otsu, thr_noise, 45.0))
    p98 = float(np.percentile(diff, 98))
    thr = min(thr, max(thr_noise, 0.45 * p98))

    faktor = 1.20 - 0.004 * float(sensitivitas)  # sensitivitas tinggi -> ambang lebih rendah
    thr = float(np.clip(thr * faktor, thr_noise * 0.9, 60.0))

    fg_otsu = (diff > thr).astype(np.uint8) * 255

    # Tambahan dukungan adaptive threshold lokal pada jarak Lab agar koin perak di alas terang tetap tertangkap
    h, w = diff.shape[:2]
    blk = _ganjil(min(h, w) * 0.14, minimum=15)
    fg_adap = cv2.adaptiveThreshold(d8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, -4)
    gate_noise = (diff > max(7.5, 0.95 * model["noise"])).astype(np.uint8) * 255
    fg_local = cv2.bitwise_and(fg_adap, gate_noise)

    fg = cv2.bitwise_or(fg_otsu, fg_local)
    return fg, thr


def isi_lubang_cembung(mask, soliditas_min=0.78, luas_noise=12):
    """
    Isi lubang di dalam foreground HANYA jika lubang itu bintik kecil atau berbentuk cembung
    (kilau logam / relief di dalam satu koin). Celah di antara koin-koin yang bersentuhan
    berbentuk cekung (soliditas rendah) sehingga dibiarkan -> tidak muncul koin hantu.
    """
    terpadding = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = cv2.bitwise_not(terpadding)
    n, label, stat, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    luar = label[0, 0]
    id_isi = []
    for i in range(1, n):
        if i == luar:
            continue
        luas = int(stat[i, cv2.CC_STAT_AREA])
        if luas <= luas_noise:
            id_isi.append(i)
            continue
        x = int(stat[i, cv2.CC_STAT_LEFT])
        y = int(stat[i, cv2.CC_STAT_TOP])
        bw = int(stat[i, cv2.CC_STAT_WIDTH])
        bh = int(stat[i, cv2.CC_STAT_HEIGHT])
        sub = (label[y:y + bh, x:x + bw] == i).astype(np.uint8)
        kontur, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not kontur:
            continue
        cnt = max(kontur, key=cv2.contourArea)
        luas_hull = cv2.contourArea(cv2.convexHull(cnt))
        if luas / max(luas_hull, 1.0) >= soliditas_min:
            id_isi.append(i)
    hasil = terpadding.copy()
    if id_isi:
        hasil[np.isin(label, id_isi)] = 255
    return np.ascontiguousarray(hasil[1:-1, 1:-1])


def bersihkan_mask(fg):
    h, w = fg.shape[:2]
    sisi = min(h, w)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _kernel_elips(_ganjil(sisi * 0.009)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _kernel_elips(_ganjil(sisi * 0.006)))
    return isi_lubang_cembung(fg)


# ========================================================================================
# 3. DISTANCE TRANSFORM -> PUNCAK KOIN
# ========================================================================================
def hitung_distance_transform(solid):
    """Distance transform dengan tepi gambar dianggap dinding (koin terpotong tidak bergeser pusatnya)."""
    terpadding = cv2.copyMakeBorder(solid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(terpadding, cv2.DIST_L2, 5)
    return np.ascontiguousarray(dist[1:-1, 1:-1])


def cari_puncak_koin(dist, min_r):
    """
    Puncak lokal Distance Transform (cepat, via dilasi) + NMS berbasis radius.
    Satu koin menghasilkan tepat satu puncak; dua koin bersentuhan menghasilkan dua puncak.
    """
    dist_s = cv2.GaussianBlur(dist, (0, 0), 1.2)
    k = _ganjil(min_r * 1.2)
    dil = cv2.dilate(dist_s, _kernel_elips(k))
    lokal = ((dist_s >= dil - 1e-4) & (dist_s >= min_r)).astype(np.uint8)
    n, label, stat, _ = cv2.connectedComponentsWithStats(lokal, connectivity=8)

    kandidat = []
    for i in range(1, n):
        x = int(stat[i, cv2.CC_STAT_LEFT])
        y = int(stat[i, cv2.CC_STAT_TOP])
        bw = int(stat[i, cv2.CC_STAT_WIDTH])
        bh = int(stat[i, cv2.CC_STAT_HEIGHT])
        anggota = (label[y:y + bh, x:x + bw] == i)
        nilai_sub = dist_s[y:y + bh, x:x + bw]
        nilai = float(nilai_sub[anggota].max())
        atas = anggota & (nilai_sub >= nilai - 0.25)
        ys_a, xs_a = np.nonzero(atas)
        if xs_a.size == 0:
            continue
        kandidat.append((x + float(xs_a.mean()), y + float(ys_a.mean()), nilai))

    kandidat.sort(key=lambda t: -t[2])
    puncak = []
    for (px, py, pr) in kandidat:
        terlalu_dekat = False
        for (ex, ey, er) in puncak:
            if math.hypot(px - ex, py - ey) < 0.85 * max(pr, er):
                terlalu_dekat = True
                break
        if not terlalu_dekat:
            puncak.append((px, py, pr))

    if puncak:
        r_ref = float(np.percentile([p[2] for p in puncak], 90))
        puncak = [p for p in puncak if p[2] >= max(min_r, 0.30 * r_ref)]
    return puncak


# ========================================================================================
# 4. WATERSHED
# ========================================================================================
def _partisi_terdekat(solid, puncak):
    """Fallback bila cv2.watershed gagal: partisi berbobot-radius (jarak ke tepi lingkaran terdekat)."""
    h, w = solid.shape[:2]
    bg_id = len(puncak) + 1
    yy, xx = np.indices((h, w))
    xx = xx.astype(np.float32)
    yy = yy.astype(np.float32)
    terbaik = np.full((h, w), np.inf, dtype=np.float32)
    indeks = np.zeros((h, w), dtype=np.int32)
    for i, (px, py, pr) in enumerate(puncak):
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) - pr
        m = d < terbaik
        terbaik[m] = d[m]
        indeks[m] = i + 1
    return np.where(solid > 0, indeks, bg_id).astype(np.int32)


def segmentasi_watershed(citra_bgr, solid, puncak):
    """
    Watershed dengan marker besar (0.8 x radius lingkaran dalam tiap koin) dan marker alas pasti.
    Koin yang bersentuhan terpisah tepat di leher pertemuannya.
    """
    h, w = solid.shape[:2]
    bg_id = len(puncak) + 1
    penanda = np.zeros((h, w), dtype=np.int32)
    alas_pasti = cv2.dilate(solid, _kernel_elips(3)) == 0
    penanda[alas_pasti] = bg_id
    for i, (px, py, pr) in enumerate(puncak):
        cv2.circle(penanda, (int(round(px)), int(round(py))), max(2, int(round(pr * 0.8))), i + 1, -1)
    try:
        cv2.watershed(citra_bgr, penanda)
    except Exception:
        penanda = _partisi_terdekat(solid, puncak)
    return penanda, bg_id


# ========================================================================================
# 5. EKSTRAKSI FITUR ROI 70% & VERIFIKASI TEPI LINGKARAN (ANTI-KOIN HANTU)
# ========================================================================================
def _ekstrak_fitur_roi(cx, cy, rx, ry, angle, lab_u8, hsv, lap_map, proc_w, proc_h):
    """
    TAHAP A: Ekstrak fitur warna & tekstur emboss hanya dari ROI 70% radius dalam
    agar bebas bayangan tepi. Menghasilkan median Lab (uint8 & L CIE), median HSV (H, S, V),
    std_L, lap_var, is_gold_flag, skor is_gold, serta skor nikel.
    """
    r_pad = int(math.ceil(max(rx, ry) * 0.85)) + 3
    x0 = max(0, int(round(cx)) - r_pad)
    x1 = min(proc_w, int(round(cx)) + r_pad + 1)
    y0 = max(0, int(round(cy)) - r_pad)
    y1 = min(proc_h, int(round(cy)) + r_pad + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    ax_x = max(3, int(round(rx * 0.70)))
    ax_y = max(3, int(round(ry * 0.70)))
    cv2.ellipse(
        mask,
        (int(round(cx - x0)), int(round(cy - y0))),
        (ax_x, ax_y),
        math.degrees(angle), 0, 360, 255, -1
    )
    mask_bool = mask > 0
    if int(np.count_nonzero(mask_bool)) < 16:
        return None

    pix_lab = lab_u8[y0:y1, x0:x1][mask_bool]
    pix_hsv = hsv[y0:y1, x0:x1][mask_bool]
    pix_lap = lap_map[y0:y1, x0:x1][mask_bool]

    med_L_u8 = float(np.median(pix_lab[:, 0]))
    med_a_u8 = float(np.median(pix_lab[:, 1]))
    med_b_u8 = float(np.median(pix_lab[:, 2]))
    std_L = float(np.std(pix_lab[:, 0]))
    med_L_cie = med_L_u8 * (100.0 / 255.0)

    med_H = float(np.median(pix_hsv[:, 0]))
    med_S = float(np.median(pix_hsv[:, 1]))
    med_V = float(np.median(pix_hsv[:, 2]))
    lap_var = float(np.var(pix_lap)) if pix_lap.size > 0 else 0.0

    # Kriteria warna kuning/emas Rp 500 Kuningan (median b_lab >= 139, S >= 42, H 12..38)
    is_gold_flag = (med_b_u8 >= 139.0) and (med_S >= 42.0) and (12.0 <= med_H <= 38.0)
    if is_gold_flag:
        gold_boost = ((med_b_u8 - 139.0) / 30.0) * 0.25 + ((med_S - 42.0) / 80.0) * 0.20
        is_gold_score = float(np.clip(0.55 + gold_boost, 0.55, 1.0))
    else:
        sub_b = max(0.0, (med_b_u8 - 128.0) / 14.0) * 0.16
        sub_s = max(0.0, (med_S - 22.0) / 35.0) * 0.14
        is_gold_score = float(np.clip(sub_b + sub_s, 0.0, 0.32))

    # Kriteria logam baja-nikel Rp 1000 (lebih gelap/sedang + kontras relief tinggi + saturasi rendah)
    if not is_gold_flag:
        dark_comp = float(np.clip((168.0 - med_L_u8) / 48.0, 0.0, 1.0))
        std_comp = float(np.clip((std_L - 12.0) / 22.0, 0.0, 1.0))
        lap_comp = float(np.clip(lap_var / 650.0, 0.0, 1.0))
        relief_comp = 0.55 * std_comp + 0.45 * lap_comp
        chroma_pen = 0.15 if med_S > 38.0 else 0.0
        nikel_score = float(np.clip(0.46 * dark_comp + 0.54 * relief_comp - chroma_pen, 0.0, 1.0))
    else:
        nikel_score = 0.0

    return {
        "sat": med_S,
        "hue": med_H,
        "val": med_V,
        "lab_L": med_L_cie,
        "lab_L_u8": med_L_u8,
        "lab_a": med_a_u8 - 128.0,
        "lab_b": med_b_u8 - 128.0,
        "lab_a_u8": med_a_u8,
        "lab_b_u8": med_b_u8,
        "std_L": std_L,
        "lap_var": lap_var,
        "is_gold": round(is_gold_score, 3),
        "is_gold_flag": bool(is_gold_flag),
        "nikel_score": round(nikel_score, 3),
    }


def _verifikasi_cincin_tepi(cx, cy, rx, ry, angle, circularity, edges_band, solid, proc_w, proc_h, edge_thr):
    """
    Edge-Ring Verification (36 titik keliling, toleransi +-3px) + filter ukuran, kebulatan, dan tepi bingkai.
    Return (edge_score, fg_ratio, ok).
    """
    min_dim = float(min(proc_w, proc_h))
    r_avg = float((rx + ry) / 2.0)
    aspect = float(min(rx, ry) / max(rx, ry, 1e-6))

    # 1. Filter Kebulatan Ketat & Ukuran Wajar
    if aspect < 0.80 or circularity < 0.72:
        return 0.0, 0.0, False
    if r_avg < max(18.0, 0.025 * min_dim) or r_avg > 0.45 * min_dim:
        return 0.0, 0.0, False

    # 2. Sampling 36 titik sepanjang keliling elips kandidat
    thetas = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    lx = rx * np.cos(thetas)
    ly = ry * np.sin(thetas)
    px = np.round(cx + lx * cos_a - ly * sin_a).astype(np.int32)
    py = np.round(cy + lx * sin_a + ly * cos_a).astype(np.int32)

    valid = (px >= 0) & (px < proc_w) & (py >= 0) & (py < proc_h)
    out_frac = 1.0 - (float(np.count_nonzero(valid)) / 36.0)

    # 3. Filter Tepi Bingkai Foto (buang objek terpotong parah di tepi)
    if out_frac > 0.25:
        return 0.0, 0.0, False
    near_edge = (cx < r_avg * 0.72) or (cy < r_avg * 0.72) or (cx > proc_w - r_avg * 0.72) or (cy > proc_h - r_avg * 0.72)
    if near_edge and (out_frac > 0.06 or circularity < 0.82):
        return 0.0, 0.0, False

    edge_hits = int(np.count_nonzero(edges_band[py[valid], px[valid]]))
    edge_score = float(edge_hits) / 36.0
    if edge_score < edge_thr:
        return edge_score, 0.0, False

    # Hitung fraksi mask foreground dalam area dalam (mencegah lingkaran hantu di ruang kosong polos)
    ix = np.clip(np.round(cx + 0.55 * (lx * cos_a - ly * sin_a)).astype(np.int32), 0, proc_w - 1)
    iy = np.clip(np.round(cy + 0.55 * (lx * sin_a + ly * cos_a)).astype(np.int32), 0, proc_h - 1)
    fg_hits = int(np.count_nonzero(solid[iy, ix]))
    fg_ratio = float(fg_hits) / 36.0
    return edge_score, fg_ratio, True


_RING_THETAS = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
_RING_COS = np.cos(_RING_THETAS)
_RING_SIN = np.sin(_RING_THETAS)

_REFIT_OFFS = np.arange(-10, 11, 2, dtype=np.float32)  # -10..+10 px step 2 (11x11=121)
_REFIT_MULTS = np.array([0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08], dtype=np.float32)  # +-8%
_DX_G, _DY_G, _MULT_G = np.meshgrid(_REFIT_OFFS, _REFIT_OFFS, _REFIT_MULTS, indexing="ij")
_DX_FLAT = _DX_G.ravel()[:, None]
_DY_FLAT = _DY_G.ravel()[:, None]
_MULT_FLAT = _MULT_G.ravel()[:, None]
_ANCHOR_PEN = (
    1.0
    - 0.004 * (np.hypot(_DX_G.ravel(), _DY_G.ravel()) / 10.0)
    - 0.015 * np.abs(_MULT_G.ravel() - 1.0)
).astype(np.float32)
_COS_ROW = _RING_COS.astype(np.float32)[None, :]
_SIN_ROW = _RING_SIN.astype(np.float32)[None, :]


def _refit_radial_rim(cx0, cy0, r0, gx, gy, proc_w, proc_h):
    """
    2D Center + Radial Gradient Alignment Refitting (-10..+10 px step 2px, +-8% radius):
    Mengunci lingkaran tepat di pusat bingkai bulat logam koin berdasarkan penyelarasan
    gradien radial |gx*cos(theta) + gy*sin(theta)| pada 36 titik keliling, sehingga otomatis
    mengabaikan bayangan lurus atau pinggiran koin tetangga yang menempel.
    """
    r_arr = np.float32(r0) * _MULT_FLAT
    cx_arr = np.float32(cx0) + _DX_FLAT
    cy_arr = np.float32(cy0) + _DY_FLAT
    px = np.rint(cx_arr + r_arr * _COS_ROW).astype(np.int32)
    py = np.rint(cy_arr + r_arr * _SIN_ROW).astype(np.int32)

    valid = (px >= 0) & (px < proc_w) & (py >= 0) & (py < proc_h) & (r_arr >= 14.0)
    px_c = np.clip(px, 0, proc_w - 1)
    py_c = np.clip(py, 0, proc_h - 1)
    gx_s = gx[py_c, px_c]
    gy_s = gy[py_c, px_c]

    radial = np.abs(gx_s * _COS_ROW + gy_s * _SIN_ROW) * valid
    valid_cnt = np.count_nonzero(valid, axis=1)
    scores = (np.sum(radial, axis=1) / 36.0) * _ANCHOR_PEN
    scores = np.where(valid_cnt >= 27, scores, -1.0)
    best_i = int(np.argmax(scores))
    if scores[best_i] <= 0.0:
        return float(cx0), float(cy0), float(r0)
    return float(cx_arr[best_i, 0]), float(cy_arr[best_i, 0]), float(r_arr[best_i, 0])


def analisis_wilayah(penanda, solid, lab_u8, hsv, lap_map, edges_band, gx, gy, puncak_i, label_id, bg_id, edge_thr):
    """
    Jalur A (Watershed + Contour Circularity >= 0.72 + Radial Gradient Rim Refit
    pada citra grayscale asli agar anti-terpotong silau dan anti-bergeser).
    """
    px, py, pr = puncak_i
    h, w = solid.shape[:2]
    r = int(math.ceil(pr * 2.4)) + 4
    x0 = max(0, int(px) - r)
    x1 = min(w, int(px) + r + 1)
    y0 = max(0, int(py) - r)
    y1 = min(h, int(py) + r + 1)

    sub = penanda[y0:y1, x0:x1]
    reg = ((sub == label_id) & (solid[y0:y1, x0:x1] > 0)).astype(np.uint8) * 255
    reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, _kernel_elips(_ganjil(pr * 0.25)))

    kontur, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not kontur:
        return None
    cnt = max(kontur, key=cv2.contourArea)
    luas = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    if luas < 80.0 or len(cnt) < 10 or perim <= 1e-6:
        return None

    circularity = float((4.0 * math.pi * luas) / (perim * perim))
    hull = cv2.convexHull(cnt)
    soliditas = luas / max(float(cv2.contourArea(hull)), 1.0)
    if circularity < 0.72 or soliditas < 0.75:
        return None

    (mcx, mcy), mr = cv2.minEnclosingCircle(hull)
    r_ekuiv = math.sqrt(luas / math.pi)
    r0 = min(float(mr), 1.28 * r_ekuiv)
    cx_abs, cy_abs, r_refit = _refit_radial_rim(
        float(mcx) + x0, float(mcy) + y0, r0, gx, gy, w, h
    )
    rx = float(r_refit)
    ry = float(r_refit)
    sudut = 0.0
    aspect = 1.0

    edge_score, _, ok = _verifikasi_cincin_tepi(
        cx_abs, cy_abs, rx, ry, sudut, circularity, edges_band, solid, w, h, edge_thr
    )
    if not ok:
        return None

    fitur = _ekstrak_fitur_roi(cx_abs, cy_abs, rx, ry, sudut, lab_u8, hsv, lap_map, w, h)
    if fitur is None:
        return None

    kand_out = {
        "cx": float(cx_abs),
        "cy": float(cy_abs),
        "rx": rx,
        "ry": ry,
        "angle": sudut,
        "aspect": aspect,
        "circularity": round(circularity, 3),
        "soliditas": round(soliditas, 3),
        "luas": float(math.pi * rx * ry),
        "radius_px": float(r_refit),
        "edge_score": round(edge_score, 3),
        "source": "watershed",
    }
    kand_out.update(fitur)
    return kand_out


def deteksi_hough_jalur_b(gray_bilat, lab_u8, hsv, lap_map, edges_band, gx, gy, solid, sensitivitas, c_hi, edge_thr):
    """
    Jalur B: HoughCircles Adaptif + Radial Gradient Rim Refit + Edge-Ring Verification ketat.
    """
    h, w = gray_bilat.shape[:2]
    min_dim = min(h, w)
    min_r = max(18, int(round(min_dim * 0.045)))
    max_r = max(min_r + 10, int(round(min_dim * 0.32)))
    min_dist = max(20, int(round(min_dim * 0.09)))
    param1 = max(65, int(c_hi))
    param2 = int(np.clip(round(50.0 - 0.28 * float(sensitivitas)), 24, 48))

    circles = cv2.HoughCircles(
        gray_bilat,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_r,
        maxRadius=max_r
    )
    if circles is None:
        return []

    kandidat = []
    for c in circles[0]:
        cx0, cy0, r0 = float(c[0]), float(c[1]), float(c[2])
        cx, cy, r = _refit_radial_rim(cx0, cy0, r0, gx, gy, w, h)
        edge_score, fg_ratio, ok = _verifikasi_cincin_tepi(
            cx, cy, r, r, 0.0, 1.0, edges_band, solid, w, h, edge_thr
        )
        if not ok:
            continue
        fitur = _ekstrak_fitur_roi(cx, cy, r, r, 0.0, lab_u8, hsv, lap_map, w, h)
        if fitur is None:
            continue
        if fg_ratio < 0.18 and fitur["std_L"] < 5.5 and fitur["lap_var"] < 35.0:
            continue

        kand_out = {
            "cx": cx,
            "cy": cy,
            "rx": r,
            "ry": r,
            "angle": 0.0,
            "aspect": 1.0,
            "circularity": 1.0,
            "soliditas": 1.0,
            "luas": float(math.pi * r * r),
            "radius_px": r,
            "edge_score": round(edge_score, 3),
            "source": "hough",
        }
        kand_out.update(fitur)
        kandidat.append(kand_out)
    return kandidat


# ========================================================================================
# 6. KLASIFIKASI PCD KLASIK 3 TAHAP (MURNI DIAMETER RESMI BI + WARNA CIE LAB & HSV)
# ========================================================================================
def klasifikasi_koin_rupiah(koin_list, px_per_mm_manual=None):
    """
    KLASIFIKASI PCD KLASIK DETERMINISTIK (3 TAHAP):
      Tahap 1: Warna Emas (CIE Lab b_lab >= 139, HSV S >= 42, 12 <= H <= 38) pada ROI 70%
               -> Rp 500 Kuningan (IDR_500_KUNING, 27.0 mm).
      Tahap 2: Skala Spasial px_per_mm:
               1) Kalibrasi manual (`px_per_mm_manual > 0`) jika diberikan.
               2) Jangkar emas: `median(diameter_emas) / 27.0`.
               3) Auto Scale:
                  - Campuran (`len >= 2` & `max_d / min_d >= 1.11`): klaster teratas (`d >= max_d * 0.96`),
                    `base_s = median(top_cluster) / 27.0`, fine-tune +-1.5% (step 0.2%) terhadap
                    diameter resmi BI `[23.0, 24.15, 25.0, 27.0]`.
                  - Seragam / koin tunggal (`len == 1` atau `max_d / min_d < 1.11`):
                    `median(d_list) / 27.0` (default Rp 500 Perak, tidak pernah jangkar ke 23.0 mm).
      Tahap 3: Klasifikasi Koin Non-Emas:
               - Guard koin seragam (tanpa kalibrasi manual): bila `max_d / min_d < 1.11`,
                 semua koin non-emas dalam +-8% dari `median(d_list)` -> seragam Rp 500 Perak.
               - Pembeda halus Nikel (Rp 1000 vs Rp 200) khusus foto campuran:
                 hanya pada rentang `24.00 <= est_mm <= 25.25` jika `b_lab - base_silver_b >= 3.2`
                 (`base_silver_b = persentil ke-25 b_lab koin non-emas`) -> Rp 1000.
               - Batas titik tengah resmi BI:
                 `>= 26.00` -> Rp 500 Perak | `24.58..26.00` -> Rp 200 |
                 `23.58..24.58` -> Rp 1000 | `< 23.58` -> Rp 100.
    """
    if not koin_list:
        return []

    ref_diams = [23.0, 24.15, 25.0, 27.0]
    d_list = [2.0 * float(c.get("radius_px", 1.0)) for c in koin_list]
    max_d = max(d_list)
    min_d = max(min(d_list), 1e-6)
    med_d = float(np.median(d_list))
    ratio_span = max_d / min_d

    # Tahap 1: Pisahkan koin emas (Rp 500 Kuningan)
    gold_coins = [
        c for c in koin_list
        if c.get("is_gold_flag", False) or float(c.get("is_gold", 0.0)) >= 0.48
    ]
    gold_ids = {id(c) for c in gold_coins}
    non_gold = [c for c in koin_list if id(c) not in gold_ids]

    # Tahap 2: Penentuan Skala px_per_mm
    has_manual = (px_per_mm_manual is not None and float(px_per_mm_manual) > 0.0)
    if has_manual:
        px_per_mm = float(px_per_mm_manual)
    elif gold_coins:
        gold_diams = [2.0 * float(c.get("radius_px", 1.0)) for c in gold_coins]
        px_per_mm = float(np.median(gold_diams)) / 27.0
    elif len(d_list) >= 2 and ratio_span >= 1.11:
        top_cluster = [d for d in d_list if d >= max_d * 0.96]
        base_s = float(np.median(top_cluster)) / 27.0
        best_err = float("inf")
        best_scale = base_s
        for mult in np.arange(0.985, 1.0151, 0.002):
            s = base_s * float(mult)
            if s <= 1e-6:
                continue
            total_err = 0.0
            for diam_px in d_list:
                est = diam_px / s
                total_err += min((est - rd) ** 2 for rd in ref_diams)
            if total_err < best_err:
                best_err = total_err
                best_scale = s
        px_per_mm = best_scale
    else:
        # Seragam atau koin tunggal -> jangkar default ke 27.0 mm (Rp 500 Perak)
        px_per_mm = med_d / 27.0

    px_per_mm = max(float(px_per_mm), 1e-6)

    # Guard seragam (tanpa kalibrasi manual dan tanpa jangkar emas)
    is_uniform_uncalibrated = (
        (not has_manual)
        and (len(gold_coins) == 0)
        and (len(d_list) == 1 or ratio_span < 1.11)
    )

    # Baseline b_lab perak (persentil ke-25 koin non-emas) khusus untuk foto campuran
    is_mixed_photo = (len(non_gold) >= 2) and (not is_uniform_uncalibrated)
    base_silver_b = (
        float(np.percentile([float(c.get("lab_b_u8", 128.0)) for c in non_gold], 25))
        if is_mixed_photo else 128.0
    )

    # Tahap 3: Klasifikasi akhir setiap koin
    hasil = []
    for idx_c, c in enumerate(koin_list):
        diam_px = d_list[idx_c]
        est_mm = diam_px / px_per_mm
        c["est_mm"] = round(est_mm, 2)
        c["px_per_mm_used"] = px_per_mm

        if float(c.get("aspect", 1.0)) < 0.80:
            c["status"] = "Meragukan"
            hasil.append("UNCLASSIFIED")
            continue

        # 1. Koin Emas -> Rp 500 Kuningan
        if id(c) in gold_ids:
            c["status"] = "Terklasifikasi"
            hasil.append("IDR_500_KUNING")
            continue

        # 2. Guard koin seragam (tanpa kalibrasi manual) -> Rp 500 Perak seragam
        if is_uniform_uncalibrated and (abs(diam_px - med_d) / max(med_d, 1e-6) <= 0.08):
            c["status"] = "Terklasifikasi"
            hasil.append("IDR_500_PERAK")
            continue

        # 3. Validasi rentang diameter wajar Rupiah
        if est_mm < 21.0 or est_mm > 29.5:
            c["status"] = "Meragukan"
            hasil.append("UNCLASSIFIED")
            continue

        # 4. Pembeda halus Nikel (Rp 1000 vs Rp 200) khusus foto campuran di zona 24.00..25.25 mm
        b_lab_u8 = float(c.get("lab_b_u8", 128.0))
        if is_mixed_photo and (24.00 <= est_mm <= 25.25) and ((b_lab_u8 - base_silver_b) >= 3.2):
            kode = "IDR_1000"
        elif est_mm >= 26.00:
            kode = "IDR_500_PERAK"
        elif est_mm >= 24.58:
            kode = "IDR_200"
        elif est_mm >= 23.58:
            kode = "IDR_1000"
        else:
            kode = "IDR_100"

        c["status"] = "Terklasifikasi"
        hasil.append(kode)

    return hasil


# ========================================================================================
# DETEKSI OPENCV ADAPTIF HYBRID (WATERSHED + HOUGHCIRCLES)
# ========================================================================================
def deteksi_opencv_adaptif(img, target_w=800, target_h=520, sensitivitas=55,
                           use_clahe=False, remove_bg=False, px_per_mm_manual=None):
    engine = "OpenCV Classic PCD (Watershed + Hough + Radial Rim Refit + CIE Lab)"
    orig_h, orig_w = img.shape[:2]
    if min(orig_h, orig_w) < 40:
        return _laporan_kosong(engine), img.copy()

    sensitivitas = int(max(0, min(100, sensitivitas)))

    # --- 1. Auto Low-Light & White Balance Correction (sebelum preprocessing tepi) -----
    img_enh, _ = auto_enhance_low_light(img)
    img_edge_src = _apply_clahe(img_enh, clip_limit=2.3) if use_clahe else img_enh

    # --- 2. Preprocessing opsional (Hapus Background cepat OpenCV < 1.5s, anti-melar) --
    rembg_used = False
    bg_fg_mask = None
    if remove_bg:
        img_bg_clean, rembg_used, bg_fg_mask = _apply_rembg(img_enh)
        img_clahe = _apply_clahe(img_bg_clean, clip_limit=2.3) if use_clahe else img_bg_clean
    else:
        img_clahe = img_edge_src

    # --- Normalisasi ukuran proses (maks 900px) ---------------------------------------
    scale_ratio = min(float(PANJANG_PROSES) / float(max(orig_h, orig_w)), 2.0)
    proc_w = max(32, int(round(orig_w * scale_ratio)))
    proc_h = max(32, int(round(orig_h * scale_ratio)))
    interp = cv2.INTER_AREA if scale_ratio < 1.0 else cv2.INTER_LINEAR
    kecil = cv2.resize(img_clahe, (proc_w, proc_h), interpolation=interp)
    kecil_edge = cv2.resize(img_edge_src, (proc_w, proc_h), interpolation=interp) if bg_fg_mask is not None else kecil

    # Preprocessing tajam: Sobel gx/gy & Canny pada citra grayscale ASLI (sebelum remove_bg)
    gray_bilat, l_ch_raw = _extract_edge_gray(kecil_edge, use_clahe=use_clahe)
    gx = cv2.Sobel(gray_bilat, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_bilat, cv2.CV_32F, 0, 1, ksize=3)
    edges, c_hi = _auto_canny_edges(gray_bilat)
    if bg_fg_mask is not None:
        fg_mask_proc = cv2.resize(bg_fg_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)
        edges[fg_mask_proc <= 127] = 0
    edges_band = cv2.dilate(edges, _kernel_elips(7))

    k_blur = _ganjil(min(proc_w, proc_h) * 0.008, minimum=5)
    buram = cv2.GaussianBlur(kecil, (k_blur, k_blur), 0)
    lab = konversi_lab_cie(buram)
    lab_u8 = cv2.cvtColor(kecil_edge, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(kecil_edge, cv2.COLOR_BGR2HSV)
    lap_map = cv2.Laplacian(l_ch_raw, cv2.CV_32F, ksize=3)

    # --- Jalur A: Segmentasi Kontur & Watershed + Radial Gradient Rim Refit ---------
    model_latar = estimasi_model_latar(lab)
    fg, _ = buat_mask_foreground(lab, model_latar, sensitivitas)
    solid = bersihkan_mask(fg)
    dist = hitung_distance_transform(solid)
    min_r_dt = max(14.0, 0.024 * min(proc_h, proc_w))
    puncak = cari_puncak_koin(dist, min_r_dt)

    edge_thr = float(np.clip(0.45 + (55.0 - float(sensitivitas)) * 0.0015, 0.39, 0.56))

    kandidat_mentah = []
    if puncak:
        penanda, bg_id = segmentasi_watershed(buram, solid, puncak)
        for i, p in enumerate(puncak):
            res_a = analisis_wilayah(penanda, solid, lab_u8, hsv, lap_map, edges_band, gx, gy, p, i + 1, bg_id, edge_thr)
            if res_a is not None:
                kandidat_mentah.append(res_a)
    else:
        penanda = np.zeros((proc_h, proc_w), dtype=np.int32)

    # --- Jalur B: HoughCircles Adaptif (tangkap koin perak terang di alas putih) ------
    kand_hough = deteksi_hough_jalur_b(
        gray_bilat, lab_u8, hsv, lap_map, edges_band, gx, gy, solid, sensitivitas, c_hi, edge_thr
    )
    kandidat_mentah.extend(kand_hough)

    # === Siapkan visualisasi X-Ray Pipeline PCD (selalu terisi) =======================
    pipeline_images = {}
    pipeline_images["original"] = _encode_pipeline_image(kecil)
    pipeline_images["clahe"] = _encode_pipeline_image(cv2.cvtColor(gray_bilat, cv2.COLOR_GRAY2BGR))
    pipeline_images["blur"] = _encode_pipeline_image(buram)
    pipeline_images["mask_foreground"] = _encode_pipeline_image(fg)
    pipeline_images["morfologi"] = _encode_pipeline_image(solid)

    dist_vis = None
    if dist.max() > 0:
        dist_norm = np.clip(dist / dist.max() * 255.0, 0, 255).astype(np.uint8)
        try:
            dist_vis = cv2.applyColorMap(dist_norm, cv2.COLORMAP_TURBO)
        except Exception:
            dist_vis = cv2.applyColorMap(dist_norm, cv2.COLORMAP_JET)
    else:
        dist_vis = np.zeros_like(kecil)
    pipeline_images["distance_transform"] = _encode_pipeline_image(dist_vis)

    ws_vis = buram.copy()
    ws_vis[penanda == -1] = [0, 0, 255]

    if not kandidat_mentah:
        pipeline_images["watershed_final"] = _encode_pipeline_image(ws_vis)
        result = _laporan_kosong(engine)
        result["pipeline_images"] = pipeline_images
        result["rembg_used"] = rembg_used
        if rembg_used:
            result["bg_removed_image"] = pipeline_images["original"]
        return result, img_clahe.copy()

    # --- Skor Gabungan + NMS Ketat (Containment + Overlap) ----------------------------
    area_ref = math.pi * (0.20 * min(proc_w, proc_h)) ** 2
    for c in kandidat_mentah:
        area_norm = min(1.0, c["luas"] / max(area_ref, 1.0))
        jalur_bonus = 0.08 if c.get("source") == "watershed" else 0.0
        c["combo_score"] = 0.55 * c["edge_score"] + 0.25 * c["circularity"] + 0.15 * area_norm + jalur_bonus

    kandidat_mentah.sort(key=lambda c: -c["combo_score"])
    diterima = []
    for c in kandidat_mentah:
        dup = False
        for d in diterima:
            dist_c = math.hypot(c["cx"] - d["cx"], c["cy"] - d["cy"])
            if dist_c < max(d["radius_px"], c["radius_px"]) * 0.90:
                dup = True
                break
            if dist_c < (c["radius_px"] + d["radius_px"]) * 0.78:
                dup = True
                break
            if fraksi_tumpang_tindih(c, d) > 0.30:
                dup = True
                break
        if not dup:
            diterima.append(c)

    # Filter konsistensi rasio ukuran Rupiah (buang koin hantu kecil < 0.60 * r_max)
    if len(diterima) >= 2:
        r_max_all = max(c["radius_px"] for c in diterima)
        diterima = [c for c in diterima if c["radius_px"] >= r_max_all * 0.60]

    if not diterima:
        pipeline_images["watershed_final"] = _encode_pipeline_image(ws_vis)
        result = _laporan_kosong(engine)
        result["pipeline_images"] = pipeline_images
        result["rembg_used"] = rembg_used
        if rembg_used:
            result["bg_removed_image"] = pipeline_images["original"]
        return result, img_clahe.copy()

    # --- Konversi koordinat: proses -> asli -> kanvas ---------------------------------
    fx = orig_w / float(proc_w)
    fy = orig_h / float(proc_h)
    sx_kanvas = target_w / float(proc_w)
    sy_kanvas = target_h / float(proc_h)

    koin = []
    for c in diterima:
        cx_o, cy_o, rx_o, ry_o, ang_o = elips_ke_kanvas(c["cx"], c["cy"], c["rx"], c["ry"], c["angle"], fx, fy)
        cx_k, cy_k, rx_k, ry_k, ang_k = elips_ke_kanvas(c["cx"], c["cy"], c["rx"], c["ry"], c["angle"],
                                                        sx_kanvas, sy_kanvas)
        koin.append({
            "cx": cx_o, "cy": cy_o, "rx": rx_o, "ry": ry_o, "angle": ang_o,
            "aspect": c["aspect"], "sat": c["sat"], "hue": c["hue"],
            "val": c.get("val", 0.0), "is_gold": c.get("is_gold", 0.0),
            "is_gold_flag": c.get("is_gold_flag", False),
            "nikel_score": c.get("nikel_score", 0.0),
            "std_L": c.get("std_L", 0.0), "lap_var": c.get("lap_var", 0.0),
            "edge_score": c.get("edge_score", 0.0), "source": c.get("source", "hybrid"),
            "radius_px": float((rx_o + ry_o) / 2.0),
            "lab_L": c.get("lab_L", 0.0), "lab_a": c.get("lab_a", 0.0), "lab_b": c.get("lab_b", 0.0),
            "lab_b_u8": c.get("lab_b_u8", 128.0),
            "k_cx": cx_k, "k_cy": cy_k, "k_rx": rx_k, "k_ry": ry_k, "k_ang": ang_k,
        })
    koin = urutkan_baca(koin)

    # --- Klasifikasi Rupiah PCD Klasik (Diameter BI + CIE Lab/HSV) + laporan ----------
    kode_list = klasifikasi_koin_rupiah(koin, px_per_mm_manual=px_per_mm_manual)
    px_per_mm_used = float(koin[0].get("px_per_mm_used", 0.0)) if koin else 0.0

    annotated = img_clahe.copy()
    tebal = max(2, int(round(max(orig_h, orig_w) * 0.003)))
    skala_font = max(0.45, min(1.3, max(orig_h, orig_w) / 1600.0))

    total_koin = 0
    terklasifikasi = 0
    tidak_terklasifikasi = 0
    total_estimasi_idr = 0.0
    rincian_jenis = Counter()
    daftar_koin_kanvas = []

    for c, kode_final in zip(koin, kode_list):
        total_koin += 1
        r_px = float((c["rx"] + c["ry"]) / 2.0)
        print(
            f"[PCD] Coin #{total_koin} | r={r_px:.1f}px | est_mm={c.get('est_mm', 0.0):.2f} | "
            f"b_lab={c.get('lab_b_u8', 128.0):.1f} | H={c.get('hue', 0.0):.1f} | S={c.get('sat', 0.0):.1f} "
            f"-> FINAL={kode_final}"
        )

        if kode_final in KATALOG_KOIN:
            terklasifikasi += 1
            info = KATALOG_KOIN[kode_final]
            total_estimasi_idr += info["nominal"]
            rincian_jenis[info["label"]] += 1
            warna = (16, 185, 129)
            label = f"#{total_koin} {info['label']}"
            status_koin = c.get("status", "Terklasifikasi")
            nom_val = info["nominal"]
            lbl_short = info["label"]
        else:
            tidak_terklasifikasi += 1
            warna = (11, 158, 245)
            label = f"#{total_koin} Meragukan"
            status_koin = "Meragukan"
            nom_val = 0
            lbl_short = "Meragukan"

        radius_px_orig = float((c["rx"] + c["ry"]) / 2.0)

        daftar_koin_kanvas.append({
            "x": int(round(c["k_cx"])),
            "y": int(round(c["k_cy"])),
            "rx": max(6, int(round(c["k_rx"]))),
            "ry": max(5, int(round(c["k_ry"]))),
            "angle": round(c["k_ang"], 4),
            "code": kode_final,
            "nominal": nom_val,
            "value": nom_val,
            "label": lbl_short,
            "status": status_koin,
            "radius_px": round(radius_px_orig, 2),
            "est_mm": c.get("est_mm", 0.0),
            "is_gold": c.get("is_gold", 0.0),
            "is_garuda": False,
            "nikel_score": c.get("nikel_score", 0.0),
            "edge_score": c.get("edge_score", 0.0),
        })

        cv2.ellipse(
            ws_vis,
            (int(round(c["cx"] / fx)), int(round(c["cy"] / fy))),
            (max(2, int(round(c["rx"] / fx))), max(2, int(round(c["ry"] / fy)))),
            math.degrees(c["angle"]), 0, 360, (0, 255, 0), 2
        )
        cv2.ellipse(
            annotated,
            (int(round(c["cx"])), int(round(c["cy"]))),
            (max(3, int(round(c["rx"]))), max(3, int(round(c["ry"])))),
            math.degrees(c["angle"]), 0, 360, warna, tebal
        )
        cv2.putText(
            annotated, label,
            (int(round(c["cx"] - c["rx"] * 0.5)), max(20, int(round(c["cy"])))),
            cv2.FONT_HERSHEY_SIMPLEX, skala_font, warna, max(1, tebal - 1)
        )

    pipeline_images["watershed_final"] = _encode_pipeline_image(ws_vis)
    pipeline_images["result"] = _encode_pipeline_image(annotated)

    laporan = {
        "total_semua_koin": total_koin,
        "berhasil_diklasifikasi": terklasifikasi,
        "tidak_terklasifikasi": tidak_terklasifikasi,
        "total_estimasi_idr": round(total_estimasi_idr),
        "px_per_mm": round(px_per_mm_used, 3),
        "engine_digunakan": engine,
        "rincian_per_jenis": dict(rincian_jenis),
        "daftar_koin": daftar_koin_kanvas,
        "pipeline_images": pipeline_images,
        "rembg_used": rembg_used,
    }
    if rembg_used:
        laporan["bg_removed_image"] = pipeline_images["original"]
    return laporan, annotated


# ========================================================================================
# PEMROSES UTAMA (100% OpenCV)
# ========================================================================================
def proses_array_gambar(img, target_w=800, target_h=520, sensitivitas=55,
                        use_clahe=False, remove_bg=False, px_per_mm_manual=None):
    return deteksi_opencv_adaptif(
        img, target_w=target_w, target_h=target_h,
        sensitivitas=sensitivitas, use_clahe=use_clahe,
        remove_bg=remove_bg, px_per_mm_manual=px_per_mm_manual
    )


# ========================================================================================
# FLASK SERVER
# ========================================================================================
if FLASK_AVAILABLE:
    app = Flask(__name__)
    if CORS is not None:
        CORS(app)

    @app.after_request
    def add_headers(response):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

    @app.route("/")
    def index():
        resp = make_response(send_from_directory(".", "aplikasi_deteksi_koin_v10.html"))
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return resp

    @app.route("/api/health", methods=["GET", "OPTIONS"])
    @app.route("/health", methods=["GET", "OPTIONS"])
    @app.route("/status", methods=["GET", "OPTIONS"])
    def health_endpoint():
        if request.method == "OPTIONS":
            return ("", 204)
        return jsonify({
            "status": "ok",
            "online": True,
            "engine": "OpenCV (100% PCD)",
            "rembg_available": True,
            "rembg_native": REMBG_AVAILABLE,
            "pecahan_rupiah": list(KATALOG_KOIN.keys()),
        })

    @app.route("/api/detect", methods=["POST", "OPTIONS"])
    def detect_endpoint():
        if request.method == "OPTIONS":
            return ("", 204)

        img = None
        target_w = 800
        target_h = 520
        sensitivitas = 55
        use_clahe = False
        remove_bg = False
        px_per_mm_manual = None

        def _ke_float_opt(val):
            try:
                v = float(val)
                return v if v > 0 else None
            except Exception:
                return None

        if "image" in request.files:
            file_storage = request.files["image"]
            img_bytes = file_storage.read()
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img_raw = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            img = _handle_alpha_channel(img_raw)
            target_w = _ke_int(request.form.get("canvas_w", 800), 800)
            target_h = _ke_int(request.form.get("canvas_h", 520), 520)
            sensitivitas = _ke_int(request.form.get("sensitivitas", 55), 55)
            use_clahe = _ke_bool(request.form.get("use_clahe", False))
            remove_bg = _ke_bool(request.form.get("remove_bg", False))
            px_per_mm_manual = _ke_float_opt(request.form.get("px_per_mm", None))
        else:
            payload = request.get_json(silent=True) or {}
            img_b64 = payload.get("image_base64", "")
            target_w = _ke_int(payload.get("canvas_w", 800), 800)
            target_h = _ke_int(payload.get("canvas_h", 520), 520)
            sensitivitas = _ke_int(payload.get("sensitivitas", 55), 55)
            use_clahe = _ke_bool(payload.get("use_clahe", False))
            remove_bg = _ke_bool(payload.get("remove_bg", False))
            px_per_mm_manual = _ke_float_opt(payload.get("px_per_mm", None))
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            if img_b64:
                try:
                    img_bytes = base64.b64decode(img_b64)
                    np_arr = np.frombuffer(img_bytes, np.uint8)
                    img_raw = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
                    img = _handle_alpha_channel(img_raw)
                except Exception:
                    img = None

        if img is None:
            return jsonify({"status": "error", "message": "Gagal membaca file gambar"}), 400

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        target_w = max(1, target_w)
        target_h = max(1, target_h)
        sensitivitas = max(0, min(100, sensitivitas))

        try:
            laporan, _ = proses_array_gambar(
                img, target_w=target_w, target_h=target_h,
                sensitivitas=sensitivitas, use_clahe=use_clahe,
                remove_bg=remove_bg, px_per_mm_manual=px_per_mm_manual
            )
        except Exception as e:
            return jsonify({"status": "error", "message": f"Gagal memproses gambar: {e}"}), 500

        laporan["rembg_available"] = True
        laporan["rembg_native"] = REMBG_AVAILABLE
        return jsonify({"status": "ok", "laporan": laporan})

if __name__ == "__main__":
    if FLASK_AVAILABLE:
        print("=" * 65)
        print("  SISTEM DETEKSI KOIN RUPIAH INDONESIA")
        print("  100% Murni Pengolahan Citra Digital (OpenCV Hybrid)")
        print("  Pecahan: Rp 100, Rp 200, Rp 500 (Perak/Kuningan), Rp 1000")
        print(f"  rembg native: {REMBG_AVAILABLE} (OpenCV GrabCut fallback aktif)")
        print("=" * 65)
        print("[SERVER] Menjalankan di http://127.0.0.1:5000")
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
    else:
        print("[ERROR] Flask belum terpasang: pip install flask flask-cors")
