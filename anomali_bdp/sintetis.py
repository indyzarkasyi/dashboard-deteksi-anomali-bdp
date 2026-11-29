"""Pembuat data tiruan (sintetis) untuk uji coba, dashboard, dan manual.

Data ini 100% buatan: nama produk, cabang, dan angka dibangkitkan acak. Tidak ada data perusahaan di dalamnya.
Beberapa "kekacauan" sengaja dimasukkan (spasi berlebih, teks terpotong, baris kembar antar file, anomali
tersisip) supaya seluruh tahap program dapat didemonstrasikan.
"""

import numpy as np
import pandas as pd

HUB = "PUSAT REVERSE"
LOKAL = "CABANG LOKAL"
SUPPLIER = "SUPPLIER PUSAT"
PRINSIPAL = ["PRINSIPAL ALFA", "PRINSIPAL BETA", "PRINSIPAL GAMMA FARMA", "PRINSIPAL DELTA", "PRINSIPAL EPSILON"]
UOM_SKALA = {"Box": 20, "Strip": 100, "Each": 300, "Pcs": 50}

TIPE_KIRIM = [("GDG-Retur BAD ke Pusat", .35), ("GDG-Retur GOOD ke Pusat", .35),
              ("GDG-Retur BAD ke Pusat Scr Admin", .15), ("GDG-Retur GOOD ke Pusat Scr Admin", .10),
              ("GDG-Int Order", .05)]
TIPE_TERIMA = [("GDG-Int Order", .67), ("GDG-Brg Langsung", .33)]


def _produk(rng, n=80):
    uom = rng.choice(list(UOM_SKALA), n)
    return pd.DataFrame({
        "PRODUCT CODE": [f"SKU{i:04d}" for i in range(n)],
        "PRODUCT": [f"BARANG CONTOH {i:03d}" for i in range(n)],
        "PRINCIPAL": rng.choice(PRINSIPAL, n),
        "UOM BDP": uom,
        "harga": np.exp(rng.normal(10.3, 0.9, n)).round(-2).clip(1000),
        "skala": [UOM_SKALA[u] for u in uom],
    })


def _buat(rng, jenis, n_ship, prod, tanggal):
    cabang = [f"CABANG {i:02d}" for i in range(1, 13)]
    bobot = rng.dirichlet(np.ones(12) * 2)
    tipe, peluang = zip(*(TIPE_KIRIM if jenis == "KIRIM" else TIPE_TERIMA))
    baris = []
    for s in range(n_ship):
        no = f"32025{(10000 if jenis == 'TERIMA' else 20000) + s:06d}"
        t = rng.choice(tipe, p=peluang)
        tgl = tanggal[rng.integers(len(tanggal))]
        retur = "Retur" in t
        if jenis == "KIRIM":
            kirim, terima = LOKAL, (HUB if retur else rng.choice(cabang, p=bobot))
        else:
            kirim = SUPPLIER if "Langsung" in t else rng.choice(cabang + [HUB], p=np.append(bobot * .85, .15))
            terima = LOKAL
        pakai = prod.sample(n=int(np.clip(1 + rng.poisson(2.5), 1, 12)), random_state=int(rng.integers(1e9)))
        for _, p in pakai.iterrows():
            skala = p["skala"] * (3 if retur else 1)
            qty = max(1, int(round(skala * np.exp(rng.normal(0, .6)))))
            hpc = float(round(p["harga"] * (1 + rng.normal(0, .02)), 0))
            ada_ref = rng.random() < (0.92 if retur else 0.3)
            baris.append({"NO SHIPMENT": no, "TGL SHIPMENT": tgl, "CABANG KIRIM": kirim, "CABANG TERIMA": terima,
                          "TIPE TRANSAKSI": t, "PRINCIPAL": p["PRINCIPAL"], "PRODUCT CODE": p["PRODUCT CODE"],
                          "PRODUCT": p["PRODUCT"], "QTY": qty, "UOM BDP": p["UOM BDP"], "HPC BDP": hpc,
                          "REFERENCE DOC": f"REF{rng.integers(10**6, 10**7)}" if ada_ref else np.nan})
    return pd.DataFrame(baris)


def _sisipkan_anomali(rng, df, jenis):
    """Sisipkan anomali yang diketahui. Mengembalikan (df, daftar kunci anomali)."""
    kunci = []
    idx = list(rng.choice(df.index, size=max(6, int(0.012 * len(df))), replace=False))
    for i in idx[: len(idx) // 2]:           # QTY melonjak
        df.loc[i, "QTY"] = int(df.loc[i, "QTY"] * rng.integers(30, 80))
        kunci.append((jenis, df.loc[i, "NO SHIPMENT"], df.loc[i, "PRODUCT CODE"], "QTY melonjak"))
    for i in idx[len(idx) // 2: -1]:         # harga melonjak
        df.loc[i, "HPC BDP"] = df.loc[i, "HPC BDP"] * rng.integers(4, 9)
        kunci.append((jenis, df.loc[i, "NO SHIPMENT"], df.loc[i, "PRODUCT CODE"], "Harga melonjak"))
    i = idx[-1]                              # harga nol
    df.loc[i, "HPC BDP"] = 0
    kunci.append((jenis, df.loc[i, "NO SHIPMENT"], df.loc[i, "PRODUCT CODE"], "Harga nol"))
    return df, kunci


def buat_data_sintetis(n_shipment_kirim=250, n_shipment_terima=450, seed=7, dengan_kunci=False):
    """Buat (kirim_mentah, terima_mentah), dua DataFrame dengan format kolom data BDP.

    Jika dengan_kunci=True, mengembalikan juga DataFrame kunci anomali yang disisipkan (untuk pengujian)."""
    rng = np.random.default_rng(seed)
    prod = _produk(rng)
    tanggal = pd.to_datetime(rng.choice(pd.date_range("2025-02-03", "2025-12-19"), 40, replace=False))
    hasil, kunci = {}, []
    for jenis, n in (("KIRIM", n_shipment_kirim), ("TERIMA", n_shipment_terima)):
        df = _buat(rng, jenis, n, prod, tanggal)
        df, k = _sisipkan_anomali(rng, df, jenis)
        kunci += k
        df["TOTAL HPC BDP"] = df["QTY"] * df["HPC BDP"]

        if jenis == "TERIMA":                # dua shipment kembar bernilai besar
            besar = df.groupby("NO SHIPMENT")["TOTAL HPC BDP"].sum().nlargest(2).index
            for j, no in enumerate(besar):
                salin = df[df["NO SHIPMENT"] == no].copy()
                salin["NO SHIPMENT"] = f"32025{99000 + j}"
                df = pd.concat([df, salin], ignore_index=True)
                kunci.append((jenis, f"32025{99000 + j}", "*", "Shipment kembar"))
        else:                                # beberapa baris ke cabang yang sangat jarang
            for i in rng.choice(df.index[df["TIPE TRANSAKSI"] == "GDG-Int Order"], 2, replace=False):
                df.loc[i, "CABANG TERIMA"] = "CABANG 99"

        # file sumber: snapshot beberapa hari setelah tanggal shipment
        tgl_file = df["TGL SHIPMENT"] + pd.to_timedelta(rng.integers(0, 7, len(df)), unit="D")
        df["nama_file_sumber"] = [f"BDP {jenis.title()} {t.strftime('%d %b %y')}.xlsx" for t in tgl_file]
        # sebagian shipment muncul lagi di file berikutnya (baris identik)
        ulang = df[df["NO SHIPMENT"].isin(rng.choice(df["NO SHIPMENT"].unique(), max(2, n // 12), replace=False))].copy()
        ulang["nama_file_sumber"] = [f"BDP {jenis.title()} {(t + pd.Timedelta(days=7)).strftime('%d %b %y')}.xlsx"
                                     for t in ulang["TGL SHIPMENT"]]
        df = pd.concat([df, ulang], ignore_index=True)

        # satu file format lama: teks terpotong. Hanya pada baris yang namanya punya versi lengkap di file lain.
        lama = df["nama_file_sumber"] == df["nama_file_sumber"].iloc[0]
        df.loc[lama, "PRINCIPAL"] = df.loc[lama, "PRINCIPAL"].str.slice(0, 12)
        df.loc[lama & (df["CABANG TERIMA"] == HUB), "CABANG TERIMA"] = HUB[:11]
        # spasi tidak rapi di sebagian baris
        acak = rng.random(len(df)) < 0.05
        df.loc[acak, "TIPE TRANSAKSI"] = "  " + df.loc[acak, "TIPE TRANSAKSI"] + "  "
        df["TGL SHIPMENT"] = df["TGL SHIPMENT"].dt.strftime("%Y-%m-%d")
        hasil[jenis] = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if dengan_kunci:
        return hasil["KIRIM"], hasil["TERIMA"], pd.DataFrame(kunci, columns=["jenis", "NO SHIPMENT", "PRODUCT CODE", "jenis_anomali"])
    return hasil["KIRIM"], hasil["TERIMA"]
