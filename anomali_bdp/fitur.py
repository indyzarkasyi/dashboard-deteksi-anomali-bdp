"""Tahap 2: rekayasa fitur (8 fitur model) dan 5 penanda audit.

Ide dasarnya: setiap baris dibandingkan dengan "kebiasaan" yang sebanding
(tipe transaksi yang sama, produk yang sama, shipment yang sama), bukan dengan seluruh data sekaligus.
"""

import numpy as np
import pandas as pd

from .config import FITUR_MODEL, KOLOM_AUDIT, KOLOM_LAWAN, Parameter


def baseline(df, kolom, kunci, min_ref, tanpa_diri):
    """Median `kolom` pada grup `kunci`. NaN jika pembanding kurang dari `min_ref` baris."""
    nilai = df[kolom].to_numpy(dtype=float)
    hasil = np.full(len(df), np.nan)
    for pos in df.groupby(kunci).indices.values():
        if tanpa_diri:
            if len(pos) - 1 < min_ref:
                continue
            for i, p in enumerate(pos):
                hasil[p] = np.median(np.delete(nilai[pos], i))
        else:
            if len(pos) < min_ref:
                continue
            hasil[pos] = np.median(nilai[pos])
    return hasil


def log_rasio_hirarki(df, kolom, tingkat):
    """Selisih log1p antara nilai dan baseline, dengan pembanding cadangan bertingkat.

    Positif = lebih besar dari biasanya. Mengembalikan (nilai, sumber_pembanding)."""
    nilai = df[kolom].to_numpy(dtype=float)
    hasil = np.full(len(df), np.nan)
    sumber = np.array(["tidak ada"] * len(df), dtype=object)
    for nama, kunci, min_ref, tanpa_diri in tingkat:
        med = baseline(df, kolom, kunci, min_ref, tanpa_diri)
        pakai = np.isnan(hasil) & ~np.isnan(med)
        hasil[pakai] = np.log1p(nilai[pakai]) - np.log1p(med[pakai])
        sumber[pakai] = nama
    return hasil, sumber


def z_robust(x):
    """z-score yang tahan nilai ekstrem (memakai median dan MAD)."""
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    skala = np.median(np.abs(x - med)) * 1.4826
    if skala == 0 or np.isnan(skala):
        skala = np.std(x)
    if skala == 0 or np.isnan(skala):
        skala = 1.0
    return (x - med) / skala


def z_per_kelompok(nilai, kelompok, min_n):
    """z-score robust di dalam kelompok. Kelompok kecil (< min_n) dinetralkan (z = 0)."""
    nilai = np.asarray(nilai, dtype=float)
    kelompok = np.asarray(kelompok, dtype=object)
    hasil = np.zeros(len(nilai))
    for k in np.unique(kelompok):
        m = kelompok == k
        if m.sum() >= min_n:
            hasil[m] = z_robust(nilai[m])
    return hasil


def kelompok_tipe(teks):
    t = str(teks).upper()
    if "RETUR BAD" in t:
        return "RETUR_BAD"
    if "RETUR GOOD" in t:
        return "RETUR_GOOD"
    if "INT ORDER" in t:
        return "INT_ORDER"
    if "BRG LANGSUNG" in t:
        return "BRG_LANGSUNG"
    if "PST KIRIM" in t:
        return "PST_KIRIM"
    return "LAINNYA"


def bangun_fitur(df: pd.DataFrame, jenis: str, param: Parameter | None = None) -> pd.DataFrame:
    """Tambahkan 8 fitur model dan 5 penanda audit ke data bersih satu jenis (KIRIM atau TERIMA)."""
    param = param or Parameter()
    df = df.copy().reset_index(drop=True)
    df["KELOMPOK_TIPE"] = df["TIPE TRANSAKSI"].map(kelompok_tipe)

    # Fitur level baris
    df["z_log_qty_kelompok"] = z_per_kelompok(np.log1p(df["QTY"]), df["KELOMPOK_TIPE"], param.min_kelompok_baris)
    df["z_log_nilai_kelompok"] = z_per_kelompok(np.log1p(df["TOTAL HPC BDP"]), df["KELOMPOK_TIPE"],
                                                param.min_kelompok_baris)

    # Fitur baseline produk
    tingkat_qty = [
        ("produk", ["PRODUCT CODE"], param.min_ref_qty_produk, True),
        ("principal+UOM", ["PRINCIPAL", "UOM BDP"], param.min_ref_qty_luas, False),
        ("UOM", ["UOM BDP"], param.min_ref_qty_luas, False),
    ]
    lr_qty, sumber_qty = log_rasio_hirarki(df, "QTY", tingkat_qty)
    df["lr_qty_produk"] = np.where(np.isnan(lr_qty), 0.0, lr_qty)
    df["sumber_baseline_qty"] = sumber_qty
    lr_hpc, _ = log_rasio_hirarki(df, "HPC BDP", [("produk", ["PRODUCT CODE"], 1, True)])
    df["punya_baseline_hpc"] = ~np.isnan(lr_hpc)
    df["lr_hpc_produk"] = np.where(np.isnan(lr_hpc), 0.0, lr_hpc)

    # Fitur konteks shipment
    ship = df.groupby("NO SHIPMENT").agg(
        n_baris=("PRODUCT CODE", "size"), total_nilai=("TOTAL HPC BDP", "sum"), kelompok=("KELOMPOK_TIPE", "first"))
    ship["z_nilai"] = z_per_kelompok(np.log1p(ship["total_nilai"]), ship["kelompok"], param.min_kelompok_shipment)
    df["log_n_baris_shipment"] = np.log1p(df["NO SHIPMENT"].map(ship["n_baris"]).astype(float))
    df["z_log_nilai_shipment_kelompok"] = df["NO SHIPMENT"].map(ship["z_nilai"]).astype(float)
    total_ship = df["NO SHIPMENT"].map(ship["total_nilai"]).astype(float)
    df["porsi_nilai_baris"] = (df["TOTAL HPC BDP"] / total_ship.where(total_ship > 0)).fillna(0.0)

    # Kelangkaan cabang lawan
    kolom = KOLOM_LAWAN[jenis]
    porsi = df[kolom].map(df[kolom].value_counts(normalize=True)).astype(float)
    df["kelangkaan_cabang"] = -np.log(porsi)

    # Penanda audit
    df["audit_hpc_nol"] = df["HPC BDP"] <= 0
    df["audit_lonjakan_harga"] = df["punya_baseline_hpc"] & (
        df["lr_hpc_produk"].abs() >= np.log(param.batas_lonjakan_harga))
    df["audit_retur_tanpa_referensi"] = (df["KELOMPOK_TIPE"].isin(["RETUR_BAD", "RETUR_GOOD"])
                                         & ~df["ADA_REFERENCE_DOC"].astype(bool))
    df["audit_cabang_langka"] = porsi < param.batas_cabang_langka

    baris_teks = df["PRODUCT CODE"].astype(str) + ":" + df["QTY"].astype(str)
    sh = df.assign(_baris=baris_teks).groupby("NO SHIPMENT").agg(
        tgl=("TGL SHIPMENT", "first"), total_nilai=("TOTAL HPC BDP", "sum"),
        isi=("_baris", lambda s: "|".join(sorted(s))))
    jumlah_kembar = sh.groupby(["tgl", "isi"])["total_nilai"].transform("size")
    batas_nilai = sh["total_nilai"].quantile(param.persentil_nilai_kembar)
    sh["kembar"] = (jumlah_kembar >= 2) & (sh["total_nilai"] >= batas_nilai)
    df["audit_shipment_kembar"] = df["NO SHIPMENT"].map(sh["kembar"]).astype(bool)
    df["audit_jumlah"] = df[KOLOM_AUDIT].sum(axis=1)

    X = df[FITUR_MODEL].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(f"{jenis}: ada NaN atau inf pada matriks fitur")
    return df
