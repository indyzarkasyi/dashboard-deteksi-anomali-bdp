"""Tahap 1: pembersihan data BDP (Kirim dan Terima).

Prinsip: data mentah tidak diubah di tempat, nilai ekstrem tidak dihapus (bisa jadi anomali),
dan setiap perubahan dicatat di log supaya bisa ditelusuri.
"""

import re

import numpy as np
import pandas as pd

from .config import KOLOM_ASAL, Parameter

KELOMPOK_KATEGORI = {
    "CABANG": ["CABANG KIRIM", "CABANG TERIMA"],
    "TIPE TRANSAKSI": ["TIPE TRANSAKSI"],
    "UOM": ["UOM BDP"],
    "PRINCIPAL": ["PRINCIPAL"],
}

# Dua jenis retur ini BUKAN versi terpotong dari "... Scr Admin": keduanya jenis transaksi berbeda.
POLA_KECUALIKAN = re.compile(r"retur\s+(bad|good)\s+ke\s+pusat$", re.IGNORECASE)


def rapikan_spasi(seri: pd.Series) -> pd.Series:
    """Hapus spasi di awal/akhir dan ubah spasi ganda menjadi satu."""
    return seri.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def periksa_kolom(df: pd.DataFrame, nama: str) -> None:
    """Pastikan kolom yang dibutuhkan ada, dengan pesan yang mudah dipahami."""
    ada = {k.strip() for k in df.columns}
    if "Qty" in ada:
        ada.add("QTY")
    kurang = [k for k in KOLOM_ASAL if k not in ada]
    if kurang:
        raise ValueError(f"Data {nama}: kolom berikut tidak ditemukan: {kurang}")


def _usulkan_pemetaan(data: dict, kelompok: str, batas: dict) -> pd.DataFrame:
    """Cari nilai yang tampak terpotong: nilai pendek yang merupakan awalan dari tepat satu nilai lebih panjang."""
    kolom_list = KELOMPOK_KATEGORI[kelompok]
    maks = batas.get(kelompok)
    nilai = pd.concat([data[d][k] for d in data for k in kolom_list]).dropna()
    frek = nilai.value_counts()
    semua = frek.index.tolist()
    baris = []
    for v in semua:
        if maks is not None and len(v) > maks:
            continue
        kandidat = [w for w in semua if len(w) > len(v) and w.startswith(v)]
        if kandidat:
            baris.append({"kelompok": kelompok, "nilai_terpotong": v, "jumlah_baris": int(frek[v]),
                          "kandidat_lengkap": kandidat, "otomatis": len(kandidat) == 1})
    return pd.DataFrame(baris, columns=["kelompok", "nilai_terpotong", "jumlah_baris",
                                        "kandidat_lengkap", "otomatis"])


def bersihkan(raw: dict, param: Parameter | None = None):
    """Bersihkan dict {"KIRIM": df, "TERIMA": df}. Mengembalikan (data_bersih, log_cleaning, pemetaan)."""
    param = param or Parameter()
    log = []

    def catat(dataset, langkah, kolom, n, ket=""):
        log.append({"dataset": dataset, "langkah": langkah, "kolom": kolom,
                    "baris_terdampak": int(n), "keterangan": ket})

    data = {}
    for nama, df in raw.items():
        periksa_kolom(df, nama)
        d = df.copy()
        d["JENIS_BDP"] = nama
        d["ID_BARIS_ASAL"] = [f"{nama}_{i}" for i in range(len(d))]
        d.columns = d.columns.str.strip()
        d = d.rename(columns={"Qty": "QTY"})
        catat(nama, "Seragamkan nama kolom", "-", 0, "Hapus spasi pada nama kolom, Qty menjadi QTY")
        data[nama] = d

    # Rapikan spasi pada kolom teks
    for nama, d in data.items():
        for kolom in d.columns:
            if pd.api.types.is_numeric_dtype(d[kolom]) or pd.api.types.is_datetime64_any_dtype(d[kolom]) \
                    or pd.api.types.is_bool_dtype(d[kolom]) or kolom in ("ID_BARIS_ASAL", "JENIS_BDP"):
                continue
            if kolom in ("QTY", "HPC BDP", "TOTAL HPC BDP", "TGL SHIPMENT"):
                continue
            asli = d[kolom].astype("string")
            rapi = rapikan_spasi(d[kolom])
            rapi = rapi.mask(rapi == "", pd.NA)
            berubah = int((asli.fillna("<NA>") != rapi.fillna("<NA>")).sum())
            d[kolom] = rapi
            if berubah:
                catat(nama, "Rapikan spasi", kolom, berubah, "Strip, spasi ganda jadi satu, string kosong jadi NA")

    # Gabungkan nilai terpotong
    usulan = pd.concat([_usulkan_pemetaan(data, k, param.batas_panjang_terpotong) for k in KELOMPOK_KATEGORI],
                       ignore_index=True)
    pemetaan = {}
    for kelompok in KELOMPOK_KATEGORI:
        sub = usulan[(usulan["kelompok"] == kelompok) & usulan["otomatis"]] if len(usulan) else usulan
        pemetaan[kelompok] = {r["nilai_terpotong"]: r["kandidat_lengkap"][0] for _, r in sub.iterrows()
                              if not POLA_KECUALIKAN.search(r["nilai_terpotong"])}
    for nama, d in data.items():
        for kelompok, kolom_list in KELOMPOK_KATEGORI.items():
            peta = pemetaan[kelompok]
            if not peta:
                continue
            for kolom in kolom_list:
                baru = d[kolom].replace(peta)
                berubah = int((d[kolom] != baru).fillna(False).sum())
                d[kolom] = baru
                if berubah:
                    catat(nama, "Gabungkan nilai terpotong", kolom, berubah,
                          f"{len(peta)} aturan pemetaan dari kelompok {kelompok}")

    # NO SHIPMENT sebagai teks, tanggal, angka
    for nama, d in data.items():
        ns = d["NO SHIPMENT"].astype("string").str.replace(r"\.0$", "", regex=True)
        akhiran = int((d["NO SHIPMENT"].astype("string") != ns).fillna(False).sum())
        d["NO SHIPMENT"] = ns
        if akhiran:
            catat(nama, "Perbaiki format identifier", "NO SHIPMENT", akhiran, "Hapus akhiran .0")

        tgl = pd.to_datetime(d["TGL SHIPMENT"], errors="coerce")
        gagal = int(tgl.isna().sum() - d["TGL SHIPMENT"].isna().sum())
        d["TGL SHIPMENT"] = tgl
        catat(nama, "Konversi tipe data", "TGL SHIPMENT", gagal, "Baris yang gagal dikonversi ke tanggal")
        teks = d["nama_file_sumber"].astype("string").str.extract(r"(\d{1,2} [A-Za-z]{3} \d{2})")[0]
        d["TGL_FILE_SUMBER"] = pd.to_datetime(teks, format="%d %b %y", errors="coerce")

        for kolom in ("QTY", "HPC BDP", "TOTAL HPC BDP"):
            angka = pd.to_numeric(d[kolom], errors="coerce")
            gagal = int(angka.isna().sum() - d[kolom].isna().sum())
            d[kolom] = angka
            if gagal:
                catat(nama, "Konversi tipe data", kolom, gagal, "Nilai tidak bisa dibaca sebagai angka")

        d["ADA_REFERENCE_DOC"] = d["REFERENCE DOC"].notna()
        catat(nama, "Tambah penanda", "ADA_REFERENCE_DOC", int(d["ADA_REFERENCE_DOC"].sum()),
              "True jika REFERENCE DOC terisi; nilai asli tidak diimputasi")

        sebelum = len(d)
        wajib = ["NO SHIPMENT", "TGL SHIPMENT", "PRODUCT CODE", "QTY", "HPC BDP", "TOTAL HPC BDP"]
        d = d.dropna(subset=wajib)
        if len(d) < sebelum:
            catat(nama, "Buang baris tidak lengkap", ",".join(wajib), sebelum - len(d),
                  "Baris tanpa nilai pada kolom wajib dibuang (dicatat di log)")
        data[nama] = d

    # Duplikat identik (isi sama persis, hanya file sumber berbeda)
    abaikan = {"ID_BARIS_ASAL", "JENIS_BDP", "nama_file_sumber", "TGL_FILE_SUMBER"}
    for nama, d in data.items():
        tidak_sesuai = int((d["TOTAL HPC BDP"] != d["QTY"] * d["HPC BDP"]).sum())
        catat(nama, "Validasi (tanpa perubahan)", "QTY/HPC/TOTAL", tidak_sesuai,
              "Baris dengan TOTAL tidak sama dengan QTY x HPC")
        if param.hapus_duplikat_identik:
            kolom_isi = [k for k in d.columns if k not in abaikan]
            urut = d.sort_values("TGL_FILE_SUMBER", kind="stable")
            sisa = urut.drop_duplicates(subset=kolom_isi, keep="first").sort_index()
            catat(nama, "Hapus duplikat identik", "semua kolom isi", len(d) - len(sisa),
                  "Baris identik dihapus; yang dari file paling awal dipertahankan")
            d = sisa
        data[nama] = d.reset_index(drop=True)

    return data, pd.DataFrame(log), pemetaan
