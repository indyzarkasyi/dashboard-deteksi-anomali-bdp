"""Tahap 4: prioritas HIGH/MEDIUM/LOW, rangkuman shipment, sensitivitas batas, dan sampel validasi Warehouse."""

import numpy as np
import pandas as pd

from .config import KOLOM_AUDIT, URUTAN_PRIORITAS

KUOTA_SAMPEL = {"HIGH": 12, "MEDIUM": 12, "LOW": 6, "KONTROL": 10}
PILIHAN_PENILAIAN = ["Masalah nyata", "Kesalahan input", "Wajar atau terencana", "Tidak yakin"]
NILAI_TERKONFIRMASI = ["Masalah nyata", "Kesalahan input"]


def tentukan_prioritas(out: pd.DataFrame) -> pd.DataFrame:
    """Tiga sinyal: top IF, top LOF, penanda audit kuat.
    HIGH = minimal 2 sinyal; MEDIUM = 1 sinyal dari IF atau audit; LOW = hanya LOF."""
    out = out.copy()
    sinyal = out["top_if"].astype(int) + out["top_lof"].astype(int) + out["audit_kuat"].astype(int)
    label = np.select(
        [sinyal >= 2, (sinyal == 1) & (out["top_if"] | out["audit_kuat"]), (sinyal == 1) & out["top_lof"]],
        ["HIGH", "MEDIUM", "LOW"], default="NORMAL")
    out["jumlah_sinyal"] = sinyal
    out["prioritas_label"] = pd.Categorical(label, categories=URUTAN_PRIORITAS, ordered=True)
    return out


def ringkasan_prioritas(out: pd.DataFrame) -> pd.DataFrame:
    r = out["prioritas_label"].value_counts().reindex(URUTAN_PRIORITAS).rename("baris").to_frame()
    r["%_data"] = r["baris"] / len(out) * 100
    r["shipment"] = [out.loc[out["prioritas_label"] == p, "NO SHIPMENT"].nunique() for p in URUTAN_PRIORITAS]
    total = out["TOTAL HPC BDP"].sum()
    r["%_nilai"] = [out.loc[out["prioritas_label"] == p, "TOTAL HPC BDP"].sum() / total * 100 if total else 0
                    for p in URUTAN_PRIORITAS]
    return r


def prioritas_shipment(out: pd.DataFrame) -> pd.DataFrame:
    """Prioritas shipment = prioritas tertinggi di antara barisnya."""
    kode = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NORMAL": 0}
    balik = {v: k for k, v in kode.items()}
    tmp = out.assign(_kode=out["prioritas_label"].astype(str).map(kode))
    ship = tmp.groupby("NO SHIPMENT").agg(
        tgl=("TGL SHIPMENT", "first"), tipe=("TIPE TRANSAKSI", "first"), n_baris=("ID_BARIS_ASAL", "size"),
        n_baris_tinjau=("_kode", lambda s: int((s > 0).sum())), kode=("_kode", "max"),
        skor_if_maks=("skor_if", "max"), total_nilai=("TOTAL HPC BDP", "sum"))
    ship["prioritas_shipment"] = ship["kode"].map(balik)
    return ship.sort_values(["kode", "skor_if_maks"], ascending=False).drop(columns="kode")


def tabel_sensitivitas(out: pd.DataFrame, persen=(0.01, 0.02, 0.03, 0.05, 0.10)) -> pd.DataFrame:
    """Seberapa besar daftar tinjauan jika batasnya (3% bawaan) diubah."""
    N = len(out)
    nilai_total = out["TOTAL HPC BDP"].sum()
    audit_harga = out["audit_hpc_nol"] | out["audit_lonjakan_harga"]
    baris = []
    for p in persen:
        n = int(np.ceil(p * N))
        a, b = out["rank_if"] <= n, out["rank_lof"] <= n
        g = a | b
        baris.append({"batas": f"{p:.0%}", "baris_per_metode": n, "irisan_IF_LOF": int((a & b).sum()),
                      "baris_gabungan": int(g.sum()), "shipment_gabungan": out.loc[g, "NO SHIPMENT"].nunique(),
                      "%nilai": out.loc[g, "TOTAL HPC BDP"].sum() / nilai_total * 100 if nilai_total else 0,
                      "audit_harga_total": int(audit_harga.sum()), "audit_harga_di_IF": int((audit_harga & a).sum()),
                      "harapan_acak": audit_harga.sum() * p})
    return pd.DataFrame(baris).set_index("batas")


def tabel_lift(out: pd.DataFrame, kolom: str, flag: str = "top_if") -> pd.DataFrame:
    """lift = porsi di daftar tinjauan / porsi di seluruh data. Lift jauh di atas 1 = anomali menumpuk di kelompok itu."""
    semua = out[kolom].value_counts()
    top = out.loc[out[flag], kolom].value_counts().reindex(semua.index, fill_value=0)
    t = pd.DataFrame({"baris": semua, "di_daftar_tinjauan": top})
    t["%_data"] = t["baris"] / t["baris"].sum() * 100
    t["%_tinjauan"] = t["di_daftar_tinjauan"] / max(t["di_daftar_tinjauan"].sum(), 1) * 100
    t["lift"] = t["%_tinjauan"] / t["%_data"]
    return t


# ---------- Validasi Warehouse ----------

def wilson(k, n, z=1.96):
    """Rentang kepercayaan Wilson untuk proporsi k dari n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    penyebut = 1 + z ** 2 / n
    pusat = (p + z ** 2 / (2 * n)) / penyebut
    setengah = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / penyebut
    return pusat - setengah, pusat + setengah


def _ambil(out, tier, kuota, seed):
    pop = out[out["prioritas_label"] == ("NORMAL" if tier == "KONTROL" else tier)]
    s = pop.sample(n=min(kuota, len(pop)), random_state=seed).copy()
    s["strata"] = tier
    s["ukuran_populasi_strata"] = len(pop)
    return s


def buat_sampel_validasi(out: pd.DataFrame, kuota: dict | None = None, seed: int = 2025):
    """Sampel acak berstrata (HIGH/MEDIUM/LOW + KONTROL). Mengembalikan (file_buta_untuk_warehouse, kunci)."""
    kuota = kuota or KUOTA_SAMPEL
    s = pd.concat([_ambil(out, t, k, seed + i) for i, (t, k) in enumerate(kuota.items())])
    s = s.sample(frac=1, random_state=seed).reset_index(drop=True)
    s["no_urut"] = np.arange(1, len(s) + 1)
    s["baris_dalam_shipment"] = s["NO SHIPMENT"].map(out["NO SHIPMENT"].value_counts()).astype(int)
    kolom_buta = ["no_urut", "ID_BARIS_ASAL", "NO SHIPMENT", "TGL SHIPMENT", "TIPE TRANSAKSI", "PRINCIPAL", "PRODUCT",
                  "QTY", "UOM BDP", "HPC BDP", "TOTAL HPC BDP", "CABANG KIRIM", "CABANG TERIMA",
                  "baris_dalam_shipment"]
    kolom_kunci = ["ID_BARIS_ASAL", "strata", "ukuran_populasi_strata", "prioritas_label", "skor_if", "rank_if",
                   "skor_lof", "rank_lof", "alasan_statistik"] + KOLOM_AUDIT
    buta = s[kolom_buta].sort_values("no_urut").copy()
    buta["penilaian"] = ""
    buta["catatan"] = ""
    kunci = s[kolom_kunci].copy()
    kunci["prioritas_label"] = kunci["prioritas_label"].astype(str)
    return buta, kunci


def analisis_validasi(diisi: pd.DataFrame, kunci: pd.DataFrame, kuota: dict | None = None):
    """Hitung tingkat konfirmasi per strata (dengan rentang kepercayaan 95%) dari file yang sudah diisi Warehouse."""
    kuota = kuota or KUOTA_SAMPEL
    diisi = diisi.copy()
    diisi["penilaian"] = diisi["penilaian"].astype("string").str.strip()
    dinilai = diisi[diisi["penilaian"].notna() & (diisi["penilaian"] != "")]
    if dinilai.empty:
        return None
    g = dinilai.merge(kunci, on="ID_BARIS_ASAL", how="left")
    g["terkonfirmasi"] = g["penilaian"].isin(NILAI_TERKONFIRMASI)
    baris = []
    for strata in kuota:
        x = g[g["strata"] == strata]
        n, k = len(x), int(x["terkonfirmasi"].sum())
        lo, hi = wilson(k, n)
        baris.append({"strata": strata, "dinilai": n, "terkonfirmasi": k,
                      "tingkat_konfirmasi_%": k / n * 100 if n else np.nan,
                      "ci95_bawah_%": lo * 100, "ci95_atas_%": hi * 100,
                      "tidak_yakin": int((x["penilaian"] == "Tidak yakin").sum()),
                      "populasi_strata": int(x["ukuran_populasi_strata"].iloc[0]) if n else 0})
    return g, pd.DataFrame(baris).set_index("strata")
