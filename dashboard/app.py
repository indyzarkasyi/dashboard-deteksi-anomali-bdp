"""Dashboard Streamlit: deteksi anomali transaksi pengiriman dan penerimaan barang gudang.

Jalankan dari folder utama proyek:
    streamlit run dashboard/app.py

Logo (opsional): taruh file di dashboard/assets/logo.png, atau unggah lewat panel kiri.
"""

import html
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anomali_bdp import Parameter, buat_data_sintetis, jalankan_pipeline  # noqa: E402

# ------------------------------------------------------------------ pengaturan tampilan
AKSEN = "#1B4DA1"
WARNA = {"HIGH": "#D32F2F", "MEDIUM": "#F57C00", "NORMAL": "#9AA5B1"}
URUTAN = {"HIGH": 0, "MEDIUM": 1, "NORMAL": 2}
KODE = {"HIGH": 2, "MEDIUM": 1, "NORMAL": 0}
BALIK = {v: k for k, v in KODE.items()}
PENJELASAN = {
    "HIGH": "1% baris dengan skor anomali tertinggi. Menjadi prioritas pemeriksaan pertama.",
    "MEDIUM": "Baris di luar 1% teratas, tetapi masih termasuk dalam batas kandidat. Perlu ditinjau.",
    "NORMAL": "Baris di luar batas kandidat. Tetap ditampilkan pada tab Daftar Transaksi.",
}
NAMA_AUDIT = {
    "audit_hpc_nol": "Harga nol",
    "audit_lonjakan_harga": "Lonjakan harga",
    "audit_retur_tanpa_referensi": "Retur tanpa dokumen referensi",
    "audit_cabang_langka": "Cabang jarang muncul",
    "audit_shipment_kembar": "Shipment kembar",
}
FITUR = {
    "z_log_qty_kelompok": ("baris", "QTY dibanding QTY biasa pada tipe transaksi yang sama"),
    "z_log_nilai_kelompok": ("baris", "Nilai baris dibanding nilai biasa pada tipe transaksi yang sama"),
    "lr_qty_produk": ("baris", "Selisih QTY dengan QTY biasa produk yang sama"),
    "lr_hpc_produk": ("baris", "Selisih harga dengan harga produk yang sama di baris lain"),
    "log_n_baris_shipment": ("shipment", "Jumlah baris dalam satu shipment"),
    "z_log_nilai_shipment_kelompok": ("shipment", "Total nilai shipment dibanding shipment lain pada tipe yang sama"),
    "porsi_nilai_baris": ("shipment", "Porsi nilai baris terhadap total nilai shipment"),
    "kelangkaan_cabang": ("cabang", "Seberapa jarang cabang lawan transaksi itu muncul"),
}
FITUR_MODEL = list(FITUR)
LOGO_BAWAAN = Path(__file__).resolve().parent / "assets" / "logo.png"

st.set_page_config(page_title="Deteksi Anomali Transaksi Gudang", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, button, input, textarea, select, h1, h2, h3, h4,
[data-testid="stSidebar"], [data-testid="stMetric"], [data-baseweb="tab"] {{font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;}}
.block-container {{padding-top: 1.6rem; max-width: 1250px;}}
h1 {{font-size: 1.8rem !important; color: #16336B; margin-bottom: 0;}}
h2, h3 {{color: #16336B;}}
.sub {{color: #5B6677; margin: .1rem 0 .4rem; font-size: .95rem;}}
.badge {{display:inline-block; padding:.12rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600;}}
.b-contoh {{background:#FFF3C4; color:#7A5B00;}}
.b-unggah {{background:#DDF6FB; color:#0B5566;}}
.kartu {{border:1px solid #E2E8F0; border-radius:10px; padding:.85rem 1rem; background:#FFFFFF; height:100%;}}
.k-judul {{color:#5B6677; font-size:.85rem;}}
.k-nilai {{color:{AKSEN}; font-size:2rem; font-weight:700; line-height:1.15;}}
.k-ket {{color:#7B8794; font-size:.8rem;}}
.pri {{border-left:5px solid #999; background:#F7F9FC; border-radius:6px; padding:.5rem .8rem; margin-bottom:.55rem;}}
.pri span {{color:#44505F; font-size:.88rem;}}
.catatan {{background:#F1F5FB; border-left:4px solid {AKSEN}; padding:.6rem .9rem; border-radius:6px; margin:.3rem 0 1rem;
          color:#243044; font-size:.92rem;}}
</style>""", unsafe_allow_html=True)


def angka(n):
    return f"{int(n):,}".replace(",", ".")


def persen_id(x):
    return f"{x:.1%}".replace(".", ",")


def kali(x):
    return f"{x:.1f}".replace(".", ",") + "x"


def catatan(teks):
    st.markdown(f'<div class="catatan">{teks}</div>', unsafe_allow_html=True)


def tata(fig, tinggi=320):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#FFFFFF",
                      paper_bgcolor="#FFFFFF", font=dict(size=13, color="#243044"), title_font_size=15)
    fig.update_xaxes(gridcolor="#EDF1F7")
    fig.update_yaxes(gridcolor="#EDF1F7")
    return fig


def log10_aman(seri):
    s = pd.to_numeric(seri, errors="coerce")
    return np.log10(s.where(s > 0)).dropna()


# ------------------------------------------------------------------ hitungan prioritas
def hitung_prioritas(out):
    return out["prioritas"].astype(str).value_counts().reindex(list(URUTAN), fill_value=0)


def prioritas_shipment(out):
    o = out.assign(_kode=out["prioritas"].astype(str).map(KODE))
    ship = o.groupby("NO SHIPMENT").agg(
        tgl=("TGL SHIPMENT", "first"),
        tipe=("TIPE TRANSAKSI", "first"),
        n_baris=("ID_BARIS_ASAL", "size"),
        n_baris_tinjau=("_kode", lambda s: int((s > 0).sum())),
        kode=("_kode", "max"),
        skor_if_maks=("skor_if", "max"),
        total_nilai=("TOTAL HPC BDP", "sum"),
    )
    ship["prioritas_shipment"] = ship["kode"].map(BALIK)
    return ship.sort_values(["kode", "skor_if_maks"], ascending=False).drop(columns="kode")


def tabel_sensitivitas(out, daftar_persen=(0.01, 0.02, 0.03, 0.05, 0.10)):
    n_total = len(out)
    nilai_total = out["TOTAL HPC BDP"].sum()
    kolom_harga = [c for c in ("audit_hpc_nol", "audit_lonjakan_harga") if c in out.columns]
    audit_harga = out[kolom_harga].any(axis=1) if kolom_harga else pd.Series(False, index=out.index)
    baris = []
    for p in daftar_persen:
        kandidat = out["rank_if"] <= int(np.ceil(p * n_total))
        nilai = out.loc[kandidat, "TOTAL HPC BDP"].sum()
        baris.append({
            "batas": f"{p:.0%}",
            "Jumlah baris": int(kandidat.sum()),
            "Shipment terlibat": out.loc[kandidat, "NO SHIPMENT"].nunique(),
            "% nilai uang": nilai / nilai_total * 100 if nilai_total else 0,
            "% audit harga tercakup": ((audit_harga & kandidat).sum() / audit_harga.sum() * 100
                                       if audit_harga.sum() > 0 else np.nan),
        })
    return pd.DataFrame(baris).set_index("batas")


def hitung_stabilitas(out, n_pohon, persen_batas, jumlah_seed=10):
    """Jalankan Isolation Forest dengan beberapa seed, bandingkan dengan hasil utama."""
    X = out[FITUR_MODEL].to_numpy(dtype=float)
    utama = pd.Series(out["skor_if"].to_numpy())
    n = int(np.ceil(persen_batas / 100 * len(out)))
    top_utama = set(utama.nlargest(n).index)
    spearman, jaccard = [], []
    for s in range(jumlah_seed):
        model = IsolationForest(n_estimators=n_pohon, max_samples="auto", contamination="auto", random_state=s)
        skor = pd.Series(-model.fit(X).score_samples(X))
        top = set(skor.nlargest(n).index)
        spearman.append(skor.corr(utama, method="spearman"))
        jaccard.append(len(top & top_utama) / len(top | top_utama) if (top | top_utama) else 1.0)
    return pd.DataFrame({"Spearman": spearman, "Jaccard": jaccard}).describe().loc[["min", "50%", "max"]].T


def baca_validasi(file):
    """Baca file hasil validasi (CSV atau Excel). Mencoba beberapa pemisah dan encoding."""
    data = file.getvalue()
    if file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    galat = None
    for enc in ("utf-8-sig", "cp1252"):
        for opsi in ({"sep": None, "engine": "python"}, {"sep": ";"}, {"sep": ","}):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, **opsi)
                if df.shape[1] > 1:
                    return df
            except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as e:
                galat = e
    raise ValueError(f"File tidak bisa dibaca sebagai tabel ({galat})")


def lengkapi_hasil(df, persen_batas):
    """Lengkapi kolom yang belum ada (rank_if, prioritas, alasan_statistik) dari skor_if."""
    df = df.copy()
    if "rank_if" not in df.columns:
        df["rank_if"] = df["skor_if"].rank(ascending=False, method="first").astype(int)
    if "prioritas" not in df.columns:
        n_batas = int(np.ceil(persen_batas / 100 * len(df)))
        n_atas = int(np.ceil(0.01 * len(df)))
        df["prioritas"] = np.select([df["rank_if"] <= n_atas, df["rank_if"] <= n_batas],
                                    ["HIGH", "MEDIUM"], default="NORMAL")
    if "alasan_statistik" not in df.columns:
        df["alasan_statistik"] = ""
    return df


# ------------------------------------------------------------------ alasan dalam bahasa sederhana
ALASAN = {
    "z_log_qty_kelompok": ("QTY {l} besar dari biasanya untuk tipe transaksi ini",
                           "QTY {l} kecil dari biasanya untuk tipe transaksi ini"),
    "z_log_nilai_kelompok": ("Nilai baris {l} besar dari biasanya untuk tipe ini",
                             "Nilai baris {l} kecil dari biasanya untuk tipe ini"),
    "lr_qty_produk": ("QTY {l} besar dari kebiasaan produk ini", "QTY {l} kecil dari kebiasaan produk ini"),
    "lr_hpc_produk": ("Harga {l} tinggi dari harga produk ini di baris lain",
                      "Harga {l} rendah dari harga produk ini di baris lain"),
    "log_n_baris_shipment": ("Shipment berisi {l} banyak baris dari biasanya",
                             "Shipment berisi {l} sedikit baris dari biasanya"),
    "z_log_nilai_shipment_kelompok": ("Total nilai shipment {l} besar dari biasanya",
                                      "Total nilai shipment {l} kecil dari biasanya"),
    "porsi_nilai_baris": ("Baris ini mendominasi nilai shipment-nya", "Baris ini hanya porsi kecil dari nilai shipment-nya"),
    "kelangkaan_cabang": ("Cabang lawan transaksi jarang muncul", "Cabang lawan transaksi sangat umum"),
}
POLA_ALASAN = re.compile(r"([a-z_]+) \(([+-]?[0-9]+\.?[0-9]*)\)")


def daftar_alasan(teks):
    if teks is None or (not isinstance(teks, str) and pd.isna(teks)) or str(teks).strip() == "":
        return ["Tidak ada yang janggal"]
    hasil = []
    for fitur, z in POLA_ALASAN.findall(str(teks)):
        z = float(z)
        positif, negatif = ALASAN.get(fitur, (fitur, fitur))
        hasil.append((positif if z >= 0 else negatif).format(l="jauh lebih" if abs(z) >= 5 else "lebih"))
    return hasil or [str(teks)]


def kalimat_alasan(teks, maks=2):
    return "; ".join(daftar_alasan(teks)[:maks])


# ------------------------------------------------------------------ pop-up detail
@st.dialog("Detail baris", width="large")
def tampilkan_detail(baris, out, kolom_audit):
    pilih = baris["ID_BARIS_ASAL"]
    lain = out[(out["PRODUCT CODE"] == baris["PRODUCT CODE"]) & (out["ID_BARIS_ASAL"] != pilih)]
    st.markdown(f"**Baris {html.escape(str(pilih))}** &nbsp; "
                f'<span class="badge" style="background:{WARNA[baris["prioritas_label"]]};color:#fff">'
                f'{baris["prioritas_label"]}</span>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown("**Transaksi**")
    a.markdown(f"- Shipment: {baris['NO SHIPMENT']}\n- Tanggal: {baris['TGL SHIPMENT']:%d-%m-%Y}\n"
               f"- Tipe: {baris['TIPE TRANSAKSI']}\n- Produk: {baris['PRODUCT']}\n"
               f"- QTY: {angka(baris['QTY'])} {baris['UOM BDP']}\n"
               f"- Harga (HPC): Rp{angka(baris['HPC BDP'])}\n- Nilai: Rp{angka(baris['TOTAL HPC BDP'])}")
    b.markdown("**Dibanding kebiasaan produk ini**")
    if lain.empty:
        b.markdown("Belum ada baris lain dengan produk yang sama.")
    else:
        mq, mh = lain["QTY"].median(), lain["HPC BDP"].median()
        teks = [f"- Pembanding: {angka(len(lain))} baris lain"]
        if mq > 0:
            teks.append(f"- QTY biasa: {angka(mq)} (baris ini {kali(baris['QTY'] / mq)})")
        if mh > 0:
            teks.append(f"- Harga biasa: Rp{angka(mh)} (baris ini {kali(baris['HPC BDP'] / mh)})")
        b.markdown("\n".join(teks))
    st.markdown("**Alasan**")
    st.markdown("\n".join(f"- {k}" for k in daftar_alasan(baris["alasan_statistik"])))
    st.caption(f"Peringkat Isolation Forest: {angka(baris['rank_if'])} dari {angka(len(out))}")
    kena = [NAMA_AUDIT[k] for k in kolom_audit if bool(baris[k])]
    st.caption("Aturan audit yang terpenuhi: " + (", ".join(kena) if kena else "tidak ada"))
    if baris["prioritas_label"] != "NORMAL":
        st.caption("Status: menunggu validasi Warehouse.")


# ------------------------------------------------------------------ panel kiri
logo_bytes = LOGO_BAWAAN.read_bytes() if LOGO_BAWAAN.exists() else None

st.sidebar.markdown("### Pengaturan")
sumber = st.sidebar.radio("Sumber data", ["Data contoh", "Unggah CSV sendiri"])
file_kirim = file_terima = None
if sumber == "Unggah CSV sendiri":
    file_kirim = st.sidebar.file_uploader("BDP Kirim (CSV)", type="csv")
    file_terima = st.sidebar.file_uploader("BDP Terima (CSV)", type="csv")
persen = st.sidebar.slider("Batas kandidat (% baris teratas)", 1, 10, 3,
                           help="3% adalah pilihan awal, bukan angka baku. Lihat bagian 'Bagaimana jika batas diubah?'.")
seed, pohon = 42, 300  # sama dengan parameter di notebook
with st.sidebar.expander("Tampilan (opsional)"):
    nama_pt = st.text_input("Nama perusahaan", value="")
    logo_unggah = st.file_uploader("Logo (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if logo_unggah is not None:
        logo_bytes = logo_unggah.getvalue()
jalan = st.sidebar.button("Jalankan analisis", type="primary", width="stretch")
st.sidebar.caption("Hasil analisis adalah daftar baris yang perlu dicek, bukan kesimpulan bahwa baris itu salah.")

param = Parameter(persen_tinjau=persen / 100, seed=int(seed), n_estimators=int(pohon))

if jalan or "hasil" not in st.session_state:
    try:
        if sumber == "Unggah CSV sendiri":
            if not (file_kirim and file_terima):
                st.info("Unggah file CSV Kirim dan Terima di panel kiri, lalu klik **Jalankan analisis**.")
                st.stop()
            tipe = {"NO SHIPMENT": "string"}
            kirim = pd.read_csv(file_kirim, dtype=tipe, low_memory=False)
            terima = pd.read_csv(file_terima, dtype=tipe, low_memory=False)
        else:
            kirim, terima = buat_data_sintetis()
        with st.spinner("Menganalisis data..."):
            st.session_state["hasil"] = jalankan_pipeline(kirim, terima, param)
            st.session_state["sumber"] = sumber
            st.session_state["param_run"] = {"persen": persen, "seed": int(seed), "pohon": int(pohon)}
    except ValueError as e:
        st.error(f"Data tidak bisa diproses: {e}")
        st.stop()

h = st.session_state["hasil"]
contoh = st.session_state["sumber"].startswith("Data contoh")

# ------------------------------------------------------------------ kepala
if logo_bytes:
    kol_logo, kiri, kanan = st.columns([1, 5, 2], vertical_alignment="center")
    with kol_logo:
        st.image(logo_bytes, width=90)
else:
    kiri, kanan = st.columns([6, 2], vertical_alignment="center")
with kiri:
    st.markdown("# Deteksi Anomali Transaksi Gudang")
    if nama_pt.strip():
        st.markdown(f'<div class="sub">{html.escape(nama_pt.strip())}</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Analisis data pengiriman dan penerimaan barang menggunakan metode Isolation Forest</div>',
                unsafe_allow_html=True)
    if contoh:
        st.markdown('<span class="badge b-contoh">Data contoh</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge b-unggah">Data unggahan</span>', unsafe_allow_html=True)
with kanan:
    jenis = st.radio("Jenis BDP", ["KIRIM", "TERIMA"], horizontal=True)

out = h.hasil[jenis].copy()

# pengaman: lengkapi kolom yang belum ada kalau paket anomali_bdp masih versi lama
if "skor_if" not in out.columns:
    st.error("Hasil analisis tidak punya kolom 'skor_if'. Paket anomali_bdp perlu disesuaikan dengan Notebook 03.")
    st.write("Kolom yang tersedia:", list(out.columns))
    st.stop()
persen_hasil = st.session_state.get("param_run", {}).get("persen", persen)
out = lengkapi_hasil(out, persen_hasil)

semua = out.assign(prioritas_label=out["prioritas"].astype(str))
kolom_audit = [c for c in NAMA_AUDIT if c in semua.columns]

st.write("")
tab = st.tabs(["Ringkasan", "Daftar Transaksi", "Data", "Metode", "Evaluasi"])

# ------------------------------------------------------------------ 1 ringkasan
with tab[0]:
    r = hitung_prioritas(out)
    n_tinjau = int(r["HIGH"] + r["MEDIUM"])
    n_ship_tinjau = semua.loc[semua["prioritas_label"] != "NORMAL", "NO SHIPMENT"].nunique()
    kartu = [
        ("Baris dianalisis", angka(len(out)), f"{angka(out['NO SHIPMENT'].nunique())} shipment"),
        ("Kandidat anomali", angka(n_tinjau), f"{persen_id(n_tinjau / len(out))} dari seluruh baris"),
        ("Prioritas HIGH", angka(r["HIGH"]), "diperiksa lebih dulu"),
        ("Shipment terdampak", angka(n_ship_tinjau), "memuat minimal 1 kandidat"),
    ]
    for kol, (judul, nilai, ket) in zip(st.columns(4), kartu):
        kol.markdown(f'<div class="kartu"><div class="k-judul">{judul}</div><div class="k-nilai">{nilai}</div>'
                     f'<div class="k-ket">{ket}</div></div>', unsafe_allow_html=True)
    st.write("")

    g1, g2 = st.columns([3, 2])
    with g1:
        t = pd.DataFrame({"prioritas": ["HIGH", "MEDIUM", "NORMAL"],
                          "baris": [int(r["HIGH"]), int(r["MEDIUM"]), int(r["NORMAL"])]})
        t["teks"] = t["baris"].map(angka)
        fig = px.bar(t, x="prioritas", y="baris", color="prioritas", color_discrete_map=WARNA, text="teks",
                     title="Jumlah baris per prioritas")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="jumlah baris")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0, t["baris"].max() * 1.15])
        st.plotly_chart(tata(fig, 320), width="stretch")

        # pie chart di bawah diagram batang: angka ditaruh di legenda supaya tidak menumpuk
        total_baris = int(r.sum())
        nama_pie = [f"{k}: {angka(v)} baris ({persen_id(v / total_baris)})"
                    for k, v in (("Normal", r["NORMAL"]), ("MEDIUM", r["MEDIUM"]), ("HIGH", r["HIGH"]))]
        pie = go.Figure(go.Pie(
            labels=nama_pie, values=[int(r["NORMAL"]), int(r["MEDIUM"]), int(r["HIGH"])],
            hole=0.5, sort=False, direction="clockwise", textinfo="none",
            marker=dict(colors=[WARNA["NORMAL"], WARNA["MEDIUM"], WARNA["HIGH"]],
                        line=dict(color="#FFFFFF", width=2))))
        pie.update_layout(title="Perbandingan data normal dan anomali", showlegend=True,
                          legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02))
        st.plotly_chart(tata(pie, 340), width="stretch")
    with g2:
        st.markdown("**Arti prioritas**")
        for p in ("HIGH", "MEDIUM", "NORMAL"):
            st.markdown(f'<div class="pri" style="border-left-color:{WARNA[p]}"><b>{p}</b><br>'
                        f'<span>{PENJELASAN[p]}</span></div>', unsafe_allow_html=True)
    catatan("Kandidat anomali adalah baris yang sebaiknya dicek, bukan berarti pasti salah. "
            "Hasil akhir menunggu validasi dari Warehouse.")

    with st.expander("Bagaimana jika batas daftar diubah?"):
        s = tabel_sensitivitas(out)
        fig = go.Figure()
        fig.add_scatter(x=list(s.index), y=s["Jumlah baris"], mode="lines+markers+text",
                        text=[angka(v) for v in s["Jumlah baris"]], textposition="top center",
                        line=dict(color=AKSEN))
        fig.update_layout(title="Jumlah kandidat menurut batas", xaxis_title="batas (% baris teratas)",
                          yaxis_title="jumlah baris", showlegend=False)
        st.plotly_chart(tata(fig, 320), width="stretch")
        st.dataframe(s.round(1), width="stretch")

# ------------------------------------------------------------------ 2 daftar transaksi
with tab[1]:
    catatan("Semua baris transaksi ditampilkan dan diurutkan berdasarkan prioritas pemeriksaan. Kolom Alasan menjelaskan pola yang tidak biasa, bukan penyebab terjadinya anomali.")
    f1, f2, f3 = st.columns([2, 3, 2])
    mode = f1.radio("Tampilkan per", ["Baris transaksi", "Shipment"])
    pil_p = f2.multiselect("Prioritas", ["HIGH", "MEDIUM", "NORMAL"], default=["HIGH", "MEDIUM", "NORMAL"])
    pil_t = f3.multiselect("Tipe transaksi", sorted(semua["TIPE TRANSAKSI"].dropna().unique()),
                           placeholder="Semua tipe")

    if mode == "Baris transaksi":
        d = semua[semua["prioritas_label"].isin(pil_p)]
        if pil_t:
            d = d[d["TIPE TRANSAKSI"].isin(pil_t)]
        d = d.assign(_u=d["prioritas_label"].map(URUTAN)).sort_values(["_u", "rank_if"])
        st.write(f"{angka(len(d))} baris ditampilkan")
        tampil = pd.DataFrame({
            "Prioritas": d["prioritas_label"], "Shipment": d["NO SHIPMENT"],
            "Tanggal": d["TGL SHIPMENT"].dt.strftime("%d-%m-%Y"), "Tipe transaksi": d["TIPE TRANSAKSI"],
            "Produk": d["PRODUCT"], "QTY": d["QTY"], "Satuan": d["UOM BDP"], "Nilai (Rp)": d["TOTAL HPC BDP"],
            "Skor": d["skor_if"].round(3), "Alasan": d["alasan_statistik"].map(kalimat_alasan),
        })
        st.caption("Klik satu baris pada tabel untuk melihat detailnya.")
        event = st.dataframe(tampil, width="stretch", hide_index=True, height=360,
                             on_select="rerun", selection_mode="single-row", key="tabel_baris",
                             column_config={"Nilai (Rp)": st.column_config.NumberColumn(format="%d"),
                                            "Alasan": st.column_config.TextColumn(width="large")})
        st.download_button("Unduh daftar (CSV)", d.drop(columns=["_u", "audit_kuat"], errors="ignore")
                           .to_csv(index=False).encode("utf-8-sig"), file_name=f"daftar_transaksi_{jenis.lower()}.csv",
                           mime="text/csv")

        # ---- detail baris: muncul sebagai pop-up saat baris diklik
        terpilih = event.selection.rows
        if d.empty:
            st.info("Tidak ada baris yang cocok dengan filter.")
        elif not terpilih or terpilih[0] >= len(d):
            st.session_state["detail_terakhir"] = None
        else:
            baris_dipilih = d.iloc[terpilih[0]]
            id_dipilih = (jenis, str(baris_dipilih["ID_BARIS_ASAL"]))
            if st.session_state.get("detail_terakhir") != id_dipilih:
                st.session_state["detail_terakhir"] = id_dipilih
                tampilkan_detail(baris_dipilih, out, kolom_audit)
            elif st.button("Buka detail baris terpilih"):
                tampilkan_detail(baris_dipilih, out, kolom_audit)
    else:
        ship = prioritas_shipment(out).reset_index()
        ship = ship[ship["prioritas_shipment"].isin(pil_p)]
        if pil_t:
            ship = ship[ship["tipe"].isin(pil_t)]
        st.write(f"{angka(len(ship))} shipment ditampilkan. Prioritas shipment mengikuti prioritas tertinggi di antara barisnya.")
        nama_kolom = {"NO SHIPMENT": "Shipment", "tgl": "Tanggal", "tipe": "Tipe transaksi", "n_baris": "Jumlah baris",
                      "n_baris_tinjau": "Baris kandidat", "skor_if_maks": "Skor tertinggi",
                      "total_nilai": "Total nilai (Rp)", "prioritas_shipment": "Prioritas"}
        tampil = ship[list(nama_kolom)].rename(columns=nama_kolom).head(30).copy()
        tampil["Tanggal"] = pd.to_datetime(tampil["Tanggal"]).dt.strftime("%d-%m-%Y")
        tampil["Skor tertinggi"] = tampil["Skor tertinggi"].round(3)
        st.dataframe(tampil, width="stretch", hide_index=True, height=420,
                     column_config={"Total nilai (Rp)": st.column_config.NumberColumn(format="%d")})
        st.caption("Maksimal 30 shipment teratas yang ditampilkan.")

# ------------------------------------------------------------------ 3 data
with tab[2]:
    if contoh:
        st.warning("Angka di dashboard ini berasal dari data contoh, bukan hasil penelitian.")

    st.markdown("### Gambaran data")
    e1, e2 = st.columns(2)
    with e1:
        kt = out["TIPE TRANSAKSI"].value_counts(normalize=True).mul(100).rename("persen").reset_index()
        kt.columns = ["tipe", "persen"]
        fig = px.bar(kt.iloc[::-1], x="persen", y="tipe", orientation="h", color_discrete_sequence=[AKSEN],
                     title="Komposisi tipe transaksi (% baris)")
        fig.update_layout(xaxis_title="% baris", yaxis_title="")
        st.plotly_chart(tata(fig, 320), width="stretch")
    with e2:
        fig = go.Figure(go.Histogram(x=log10_aman(out["TOTAL HPC BDP"]), nbinsx=40, marker_color=AKSEN))
        fig.update_layout(title="Sebaran nilai transaksi (skala log10)", xaxis_title="log10 nilai (Rp)",
                          yaxis_title="jumlah baris")
        st.plotly_chart(tata(fig, 320), width="stretch")
    st.caption("Data berasal dari laporan berkala, jadi tidak semua hari tercatat. "
               "Tanggal kosong belum tentu berarti tidak ada transaksi.")

    with st.expander("Catatan pembersihan data"):
        st.caption("Data mentah tidak diubah. Setiap perubahan dicatat supaya bisa dilacak.")
        log = h.log_cleaning
        st.dataframe(log[log["dataset"] == jenis], width="stretch", hide_index=True)
        peta_nama = {k: v for k, v in h.pemetaan.items() if v}
        if peta_nama:
            st.write("Aturan pemetaan nilai terpotong yang dipakai:")
            st.json(peta_nama)

# ------------------------------------------------------------------ 4 metode
with tab[3]:
    st.markdown("### Metode yang dipakai")
    m1, m2, m3 = st.columns(3)
    m1.markdown('<div class="kartu"><b>Isolation Forest</b><br><span style="font-size:.9rem">'
                'Mencari baris yang mudah dipisahkan dari kebanyakan data. Semakin mudah dipisahkan, semakin janggal. '
                'Metode ini tidak butuh label benar atau salah, jadi cocok untuk data transaksi yang belum pernah diperiksa.'
                '</span></div>', unsafe_allow_html=True)
    m2.markdown('<div class="kartu"><b>Prioritas</b><br><span style="font-size:.9rem">'
                'Baris diurutkan menurut skor. 1% teratas masuk HIGH, sampai batas kandidat masuk MEDIUM, sisanya NORMAL.'
                '</span></div>', unsafe_allow_html=True)
    m3.markdown('<div class="kartu"><b>Aturan audit</b><br><span style="font-size:.9rem">'
                'Pengecekan terpisah, misalnya harga nol, lonjakan harga, dan retur tanpa dokumen referensi. '
                'Dipakai sebagai pembanding, tidak mengubah prioritas.'
                '</span></div>', unsafe_allow_html=True)

    st.markdown("### Pengaturan yang dipakai")
    pr = st.session_state.get("param_run", {"persen": persen, "seed": int(seed), "pohon": int(pohon)})
    st.dataframe(pd.DataFrame({
        "Pengaturan": ["Jumlah pohon Isolation Forest", "Seed acak", "Batas HIGH", "Batas kandidat (HIGH dan MEDIUM)"],
        "Nilai": [str(pr["pohon"]), str(pr["seed"]), "1% baris teratas", f"{pr['persen']}% baris teratas"],
    }), width="stretch", hide_index=True)

# ------------------------------------------------------------------ 5 evaluasi
with tab[4]:
    catatan("Isolation Forest tidak menggunakan label normal atau anomali sebagai acuan, sehingga akurasi belum dapat dihitung secara langsung. Evaluasi dilakukan melalui tiga aspek: kestabilan hasil deteksi, kesesuaian dengan aturan audit, dan presisi berdasarkan validasi Warehouse.")

    # ---- 1. kesesuaian dengan aturan audit
    st.markdown("### Kesesuaian dengan aturan audit")
    kandidat = out["prioritas"].astype(str) != "NORMAL"
    rasio = kandidat.mean()
    baris_audit = []
    for k in kolom_audit:
        m = out[k].astype(bool)
        total, masuk = int(m.sum()), int((m & kandidat).sum())
        harapan = total * rasio
        baris_audit.append({"Aturan audit": NAMA_AUDIT[k], "Jumlah baris": total, "Masuk kandidat": masuk,
                            "Harapan jika acak": round(harapan, 1),
                            "Lift (x)": round(masuk / harapan, 1) if harapan > 0 else np.nan})
    if baris_audit:
        st.dataframe(pd.DataFrame(baris_audit), width="stretch", hide_index=True)
        st.caption("Lift di atas 1x berarti model menangkap baris bermasalah lebih banyak daripada kebetulan. "
                   "Harapan jika acak dihitung dari proporsi baris kandidat terhadap seluruh data.")
    else:
        st.info("Kolom aturan audit tidak ditemukan pada hasil analisis.")

    # ---- kestabilan model
    st.markdown("### Kestabilan model")
    st.write("Model diuji dengan 10 pengaturan angka acak berbeda untuk melihat apakah hasil deteksinya tetap konsisten.")
    if not all(f in out.columns for f in FITUR_MODEL):
        st.info("Kolom fitur model tidak ditemukan pada hasil analisis, jadi kestabilan belum bisa dihitung.")
    else:
        kunci = f"stabilitas_{jenis}"
        if st.button("Hitung kestabilan", key=f"tombol_{kunci}"):
            pr_s = st.session_state.get("param_run", {"persen": persen, "pohon": int(pohon)})
            with st.spinner("Menjalankan 10 model..."):
                st.session_state[kunci] = hitung_stabilitas(out, pr_s["pohon"], pr_s["persen"])
        if kunci in st.session_state:
            st.dataframe(st.session_state[kunci].rename(columns={"min": "Terendah", "50%": "Median", "max": "Tertinggi"})
                         .round(3), width="stretch")
            st.caption("Spearman mendekati 1 menunjukkan bahwa urutan skor relatif konsisten meskipun seed diubah."
                       "Jaccard menunjukkan tingkat kemiripan daftar kandidat antar-seed, dengan nilai 1 berarti daftar kandidat sama persis.")

    # ---- 2. presisi dari validasi Warehouse
    st.markdown("### Presisi dari validasi Warehouse")
    st.write("Unggah daftar tinjau yang telah dilengkapi penilaian oleh pihak Warehouse.")
    file_valid = st.file_uploader("Hasil validasi (CSV atau Excel)", type=["csv", "xlsx"], key="file_validasi")
    JAWABAN_VALID = ["Masalah nyata", "Kesalahan input"]
    if file_valid is None:
        st.info("Belum ada hasil validasi. Presisi akan dihitung setelah file diunggah.")
    else:
        try:
            val = baca_validasi(file_valid)
        except Exception as e:
            st.error(f"File tidak bisa dibaca: {e}")
            val = None
        if val is not None:
            val.columns = [str(c).strip() for c in val.columns]
            val = val.rename(columns={c: c.lower() for c in val.columns if c.lower() in ("valid_anomali", "prioritas", "penilaian")})
            if "valid_anomali" not in val.columns and "penilaian" in val.columns:
                val = val.rename(columns={"penilaian": "valid_anomali"})
            # file Warehouse tidak membawa kolom prioritas, ambil dari hasil analisis lewat ID_BARIS_ASAL
            if "prioritas" not in val.columns and "ID_BARIS_ASAL" in val.columns:
                peta_pri = pd.concat([lengkapi_hasil(x, persen_hasil)[["ID_BARIS_ASAL", "prioritas"]]
                                 for x in h.hasil.values() if "skor_if" in x.columns])
                peta_pri = dict(zip(peta_pri["ID_BARIS_ASAL"].astype(str), peta_pri["prioritas"].astype(str)))
                val["prioritas"] = val["ID_BARIS_ASAL"].astype(str).map(peta_pri)
        if val is None:
            pass
        elif "valid_anomali" not in val.columns:
            st.error("File tidak punya kolom 'penilaian' atau 'valid_anomali'. Kolom yang terbaca: " + ", ".join(map(str, val.columns)))
        else:
            v = val["valid_anomali"].astype("string").str.strip()
            v_kecil = v.str.lower()
            dinilai = v.notna() & (v != "")
            yakin = dinilai & (v_kecil != "tidak yakin")
            konfirmasi = v_kecil.isin([j.lower() for j in JAWABAN_VALID])
            presisi = konfirmasi.sum() / yakin.sum() if yakin.sum() else np.nan
            k1, k2, k3 = st.columns(3)
            for kol, judul, nilai, ket in [
                (k1, "Baris sudah dinilai", angka(dinilai.sum()), f"dari {angka(len(val))} baris di file"),
                (k2, "Terkonfirmasi", angka(konfirmasi.sum()), "masalah nyata atau kesalahan input"),
                (k3, "Presisi", persen_id(presisi) if pd.notna(presisi) else "-", "tidak menghitung jawaban 'Tidak yakin'"),
            ]:
                kol.markdown(f'<div class="kartu"><div class="k-judul">{judul}</div><div class="k-nilai">{nilai}</div>'
                             f'<div class="k-ket">{ket}</div></div>', unsafe_allow_html=True)
            st.write("")
            rekap = v[dinilai].value_counts().rename_axis("Penilaian").reset_index(name="Jumlah baris")
            st.dataframe(rekap, width="stretch", hide_index=True)
            if "prioritas" in val.columns:
                per = (pd.DataFrame({"Prioritas": val["prioritas"], "yakin": yakin, "ok": konfirmasi})
                       .groupby("Prioritas").agg(Dinilai=("yakin", "sum"), Terkonfirmasi=("ok", "sum")))
                per["Presisi"] = (per["Terkonfirmasi"] / per["Dinilai"].replace(0, np.nan)).map(
                    lambda x: persen_id(x) if pd.notna(x) else "-")
                st.markdown("**Presisi menurut prioritas**")
                st.dataframe(per.reset_index(), width="stretch", hide_index=True)

    st.markdown("### Batasan")
    st.markdown("- Data berasal dari laporan berkala, bukan catatan harian yang lengkap.\n"
                "- Hasil berupa kandidat anomali yang masih memerlukan validasi dari pihak Warehouse.\n"
                "- Batas daftar tinjau sebesar 3% ditetapkan sebagai parameter awal dan dapat disesuaikan.\n"
                "- Presisi hanya mengukur ketepatan kandidat yang masuk daftar tinjau.\n"
                "- Dokumen referensi kosong dan shipment kembar diperiksa melalui aturan audit terpisah.")
