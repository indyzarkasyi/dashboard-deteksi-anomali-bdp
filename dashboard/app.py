"""Dashboard Streamlit: deteksi anomali transaksi pengiriman dan penerimaan barang gudang.

Jalankan dari folder utama proyek:
    streamlit run dashboard/app.py

Logo (opsional): taruh file di dashboard/assets/logo.png, atau unggah lewat panel kiri.
"""

import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anomali_bdp import Parameter, buat_data_sintetis, jalankan_pipeline          # noqa: E402
from anomali_bdp.prioritas import prioritas_shipment, ringkasan_prioritas, tabel_sensitivitas  # noqa: E402

# ------------------------------------------------------------------ tampilan
AKSEN = "#1B4DA1"
WARNA = {"HIGH": "#D32F2F", "MEDIUM": "#F57C00", "LOW": "#D4A400", "NORMAL": "#9AA5B1"}
URUTAN = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "NORMAL": 3}
PENJELASAN = {
    "HIGH": "Minimal 2 sinyal sepakat (Isolation Forest, LOF, atau aturan audit). Diperiksa lebih dulu.",
    "MEDIUM": "1 sinyal dari Isolation Forest atau aturan audit. Perlu dipantau.",
    "LOW": "1 sinyal hanya dari LOF. Sifatnya informasi.",
}
LOGO_BAWAAN = Path(__file__).resolve().parent / "assets" / "logo.png"

st.set_page_config(page_title="Deteksi Anomali Transaksi Gudang", layout="wide")
st.markdown(f"""<style>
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
        kalimat = (positif if z >= 0 else negatif).format(l="jauh lebih" if abs(z) >= 5 else "lebih")
        hasil.append(kalimat)
    return hasil or [str(teks)]


def kalimat_alasan(teks, maks=2):
    return "; ".join(daftar_alasan(teks)[:maks])


# ------------------------------------------------------------------ panel kiri
logo_bytes = None
if LOGO_BAWAAN.exists():
    logo_bytes = LOGO_BAWAAN.read_bytes()

st.sidebar.markdown("### Pengaturan")
sumber = st.sidebar.radio("Sumber data", ["Data contoh", "Unggah CSV sendiri"])
file_kirim = file_terima = None
if sumber == "Unggah CSV sendiri":
    file_kirim = st.sidebar.file_uploader("BDP Kirim (CSV)", type="csv")
    file_terima = st.sidebar.file_uploader("BDP Terima (CSV)", type="csv")
persen = st.sidebar.slider("Batas kandidat (% baris teratas)", 1, 10, 3,
                           help="3% adalah pilihan awal, bukan angka baku. Lihat bagian 'Bagaimana jika batas diubah?'.")
with st.sidebar.expander("Pengaturan lanjutan"):
    seed = st.number_input("Seed acak", value=42, step=1)
    pohon = st.number_input("Jumlah pohon Isolation Forest", value=300, min_value=50, max_value=1000, step=50)
    k_lof = st.number_input("Tetangga LOF (k)", value=20, min_value=5, max_value=100, step=5)
with st.sidebar.expander("Tampilan (opsional)"):
    nama_pt = st.text_input("Nama perusahaan", value="")
    logo_unggah = st.file_uploader("Logo (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if logo_unggah is not None:
        logo_bytes = logo_unggah.getvalue()
jalan = st.sidebar.button("Jalankan analisis", type="primary", width="stretch")
st.sidebar.caption("Hasil analisis adalah daftar baris yang perlu dicek, bukan kesimpulan bahwa baris itu salah.")

param = Parameter(persen_tinjau=persen / 100, seed=int(seed), n_estimators=int(pohon), k_lof=int(k_lof))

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
    st.markdown('<div class="sub">Data pengiriman dan penerimaan barang, dianalisis dengan Isolation Forest dan LOF</div>',
                unsafe_allow_html=True)
    if contoh:
        st.markdown('<span class="badge b-contoh">Data contoh</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge b-unggah">Data unggahan</span>', unsafe_allow_html=True)
with kanan:
    jenis = st.radio("Jenis BDP", ["KIRIM", "TERIMA"], horizontal=True)
out = h.hasil[jenis]
daftar = h.daftar_tinjau(jenis)
daftar = daftar.assign(prioritas_label=daftar["prioritas_label"].astype(str))

# gabungkan baris normal supaya ikut tampil
normal = out[~out["ID_BARIS_ASAL"].isin(daftar["ID_BARIS_ASAL"])].copy()
normal["prioritas_label"] = "NORMAL"
normal["alasan_statistik"] = ""
normal["sumber_tinjau"] = "-"
for kolom in ("skor_if", "rank_if"):
    if kolom not in normal.columns:
        normal[kolom] = np.nan
semua = pd.concat([daftar, normal], ignore_index=True)

st.write("")
tab = st.tabs(["Ringkasan", "Daftar Transaksi", "Data dan Metode"])

# ------------------------------------------------------------------ 1 ringkasan
with tab[0]:
    r = ringkasan_prioritas(out)
    n_tinjau = sum(int(r.loc[p, "baris"]) for p in ("HIGH", "MEDIUM", "LOW"))
    n_normal = len(out) - n_tinjau
    kartu = [
        ("Baris dianalisis", angka(len(out)), f"{angka(out['NO SHIPMENT'].nunique())} shipment"),
        ("Kandidat anomali", angka(n_tinjau), f"{persen_id(n_tinjau / len(out))} dari seluruh baris"),
        ("Prioritas HIGH", angka(r.loc["HIGH", "baris"]), "diperiksa lebih dulu"),
        ("Shipment terdampak", angka(daftar["NO SHIPMENT"].nunique()), "memuat minimal 1 kandidat"),
    ]
    for kol, (judul, nilai, ket) in zip(st.columns(4), kartu):
        kol.markdown(f'<div class="kartu"><div class="k-judul">{judul}</div><div class="k-nilai">{nilai}</div>'
                     f'<div class="k-ket">{ket}</div></div>', unsafe_allow_html=True)
    st.write("")

    g1, g2 = st.columns([3, 2])
    with g1:
        t = pd.DataFrame({"prioritas": ["HIGH", "MEDIUM", "LOW"],
                          "baris": [int(r.loc[p, "baris"]) for p in ("HIGH", "MEDIUM", "LOW")]})
        fig = px.bar(t, x="prioritas", y="baris", color="prioritas", color_discrete_map=WARNA, text="baris",
                     title="Jumlah baris per prioritas")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="jumlah baris")
        fig.update_traces(textposition="outside")
        st.plotly_chart(tata(fig, 300), width="stretch")

        # pie chart di bawah diagram batang
        pie = go.Figure(go.Pie(
            labels=["Normal", "Kandidat anomali"], values=[n_normal, n_tinjau], hole=0.45,
            marker=dict(colors=[WARNA["NORMAL"], WARNA["HIGH"]]), sort=False,
            textinfo="label+percent", pull=[0, 0.06]))
        pie.update_layout(title="Perbandingan data normal dan anomali", showlegend=False)
        st.plotly_chart(tata(pie, 320), width="stretch")
    with g2:
        st.markdown("**Arti prioritas**")
        for p in ("HIGH", "MEDIUM", "LOW"):
            st.markdown(f'<div class="pri" style="border-left-color:{WARNA[p]}"><b>{p}</b><br>'
                        f'<span>{PENJELASAN[p]}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="pri" style="border-left-color:{WARNA["NORMAL"]}"><b>NORMAL</b><br>'
                    '<span>Tidak ada sinyal anomali. Tetap ditampilkan di tab Daftar Transaksi.</span></div>',
                    unsafe_allow_html=True)
    catatan("Kandidat anomali adalah baris yang sebaiknya dicek, bukan berarti pasti salah. "
            "Hasil akhir menunggu validasi dari Warehouse.")

    with st.expander("Bagaimana jika batas daftar diubah?"):
        s = tabel_sensitivitas(out)
        fig = go.Figure()
        fig.add_scatter(x=list(s.index), y=s["baris_gabungan"], mode="lines+markers", name="Gabungan IF dan LOF",
                        line=dict(color=AKSEN))
        fig.add_scatter(x=list(s.index), y=s["irisan_IF_LOF"], mode="lines+markers", name="Irisan IF dan LOF",
                        line=dict(color=WARNA["MEDIUM"]))
        fig.update_layout(title="Ukuran daftar menurut batas", xaxis_title="batas per metode",
                          yaxis_title="jumlah baris")
        st.plotly_chart(tata(fig, 320), width="stretch")
        kolom_s = {"baris_per_metode": "Baris per metode", "irisan_IF_LOF": "Irisan IF dan LOF",
                   "baris_gabungan": "Baris gabungan", "shipment_gabungan": "Shipment terlibat",
                   "%nilai": "% nilai uang"}
        st.dataframe(s[[c for c in kolom_s if c in s.columns]].rename(columns=kolom_s).round(1), width="stretch")

# ------------------------------------------------------------------ 2 daftar transaksi
with tab[1]:
    catatan("Semua baris transaksi, diurutkan dari yang paling perlu dicek. Baris normal juga ditampilkan. "
            "Kolom <b>Alasan</b> menjelaskan apa yang tidak biasa, bukan penyebabnya.")
    f1, f2, f3 = st.columns([2, 3, 2])
    mode = f1.radio("Tampilkan per", ["Baris transaksi", "Shipment"])
    pil_p = f2.multiselect("Prioritas", ["HIGH", "MEDIUM", "LOW", "NORMAL"], default=["HIGH", "MEDIUM", "LOW", "NORMAL"])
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
        st.dataframe(tampil, width="stretch", hide_index=True, height=360,
                     column_config={"Nilai (Rp)": st.column_config.NumberColumn(format="%d"),
                                    "Alasan": st.column_config.TextColumn(width="large")})
        st.download_button("Unduh daftar (CSV)", d.drop(columns=["_u", "audit_kuat"], errors="ignore")
                           .to_csv(index=False).encode("utf-8-sig"), file_name=f"daftar_transaksi_{jenis.lower()}.csv",
                           mime="text/csv")

        # ---- detail kasus
        st.markdown("### Detail satu baris")
        if d.empty:
            st.info("Tidak ada baris yang cocok dengan filter.")
        else:
            peta = {i: f"{i} ({p}) {n}" for i, p, n in zip(d["ID_BARIS_ASAL"], d["prioritas_label"], d["PRODUCT"])}
            pilih = st.selectbox("Pilih baris", list(peta), format_func=lambda x: peta[x])
            baris = d[d["ID_BARIS_ASAL"] == pilih].iloc[0]
            asal = out[out["ID_BARIS_ASAL"] == pilih].iloc[0]
            lain = out[(out["PRODUCT CODE"] == asal["PRODUCT CODE"]) & (out["ID_BARIS_ASAL"] != pilih)]
            with st.container(border=True):
                st.markdown(f"**Baris {html.escape(str(pilih))}** &nbsp; "
                            f'<span class="badge" style="background:{WARNA[baris["prioritas_label"]]};color:#fff">'
                            f'{baris["prioritas_label"]}</span>', unsafe_allow_html=True)
                a, b, c = st.columns(3)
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
                c.markdown("**Alasan**")
                c.markdown("\n".join(f"- {k}" for k in daftar_alasan(baris["alasan_statistik"])))
                rank_lof = asal.get("rank_lof", None)
                if pd.notna(baris["rank_if"]):
                    st.caption(f"Peringkat Isolation Forest: {angka(baris['rank_if'])} dari {angka(len(out))}")
                if rank_lof is not None and pd.notna(rank_lof):
                    st.caption(f"Peringkat LOF: {angka(rank_lof)}")
                if baris["prioritas_label"] != "NORMAL":
                    st.caption(f"Sumber: {baris['sumber_tinjau']}. Status: menunggu validasi Warehouse.")
    else:
        ship = prioritas_shipment(out).reset_index()
        ship = ship[ship["prioritas_shipment"].isin(pil_p)]
        if pil_t and "tipe" in ship.columns:
            ship = ship[ship["tipe"].isin(pil_t)]
        st.write(f"{angka(len(ship))} shipment ditampilkan. Prioritas shipment mengikuti prioritas tertinggi di antara barisnya.")
        nama_kolom = {"NO SHIPMENT": "Shipment", "tgl": "Tanggal", "tipe": "Tipe transaksi", "n_baris": "Jumlah baris",
                      "n_baris_tinjau": "Baris kandidat", "skor_if_maks": "Skor tertinggi",
                      "total_nilai": "Total nilai (Rp)", "prioritas_shipment": "Prioritas"}
        tampil = ship[[c for c in nama_kolom if c in ship.columns]].rename(columns=nama_kolom).head(30).copy()
        if "Tanggal" in tampil.columns:
            tampil["Tanggal"] = pd.to_datetime(tampil["Tanggal"]).dt.strftime("%d-%m-%Y")
        if "Skor tertinggi" in tampil.columns:
            tampil["Skor tertinggi"] = tampil["Skor tertinggi"].round(3)
        st.dataframe(tampil, width="stretch", hide_index=True, height=420,
                     column_config={"Total nilai (Rp)": st.column_config.NumberColumn(format="%d")})
        st.caption("Maksimal 30 shipment teratas yang ditampilkan.")

# ------------------------------------------------------------------ 3 data dan metode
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
    pf = out.groupby("nama_file_sumber").agg(baris=("NO SHIPMENT", "size"), hari=("TGL SHIPMENT", "nunique"))
    pf["baris_per_hari_aktif"] = pf["baris"] / pf["hari"]
    fig = px.bar(pf.reset_index(), x="nama_file_sumber", y="baris_per_hari_aktif", color_discrete_sequence=[AKSEN],
                 title="Baris per hari aktif, menurut file sumber")
    fig.update_layout(xaxis_title="", yaxis_title="baris per hari aktif")
    st.plotly_chart(tata(fig, 300), width="stretch")
    st.caption("Data berasal dari laporan berkala, jadi tidak semua hari tercatat. "
               "Tanggal kosong belum tentu berarti tidak ada transaksi, dan jumlah data tiap file berbeda-beda.")

    st.markdown("### Cara kerja")
    m1, m2, m3 = st.columns(3)
    m1.markdown('<div class="kartu"><b>1. Isolation Forest (utama)</b><br><span style="font-size:.9rem">'
                'Mencari baris yang mudah dipisahkan dari kebanyakan data. Semakin mudah dipisahkan, semakin janggal.'
                '</span></div>', unsafe_allow_html=True)
    m2.markdown('<div class="kartu"><b>2. LOF (pembanding)</b><br><span style="font-size:.9rem">'
                'Mencari baris yang berada di area jauh lebih sepi dibanding tetangga terdekatnya.'
                '</span></div>', unsafe_allow_html=True)
    m3.markdown('<div class="kartu"><b>3. Prioritas</b><br><span style="font-size:.9rem">'
                'Semakin banyak sinyal yang sepakat (kedua metode dan aturan audit), semakin tinggi prioritasnya.'
                '</span></div>', unsafe_allow_html=True)

    with st.expander("Catatan pembersihan data"):
        st.caption("Data mentah tidak diubah. Setiap perubahan dicatat supaya bisa dilacak.")
        log = h.log_cleaning
        st.dataframe(log[log["dataset"] == jenis], width="stretch", hide_index=True)
        peta_nama = {k: v for k, v in h.pemetaan.items() if v}
        if peta_nama:
            st.write("Aturan pemetaan nilai terpotong yang dipakai:")
            st.json(peta_nama)

    st.markdown("### Batasan")
    st.markdown("- Data berasal dari laporan berkala, bukan catatan harian yang lengkap.\n"
                "- Hasil berupa kandidat anomali dan belum divalidasi Warehouse.\n"
                "- Batas daftar (3%) adalah pilihan awal, bukan angka baku.\n"
                "- Model hanya menilai pola yang ada pada fitur. Dokumen referensi yang kosong dan shipment kembar "
                "dicek lewat aturan audit terpisah.")
