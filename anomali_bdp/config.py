"""Pengaturan dan konstanta. Semua angka yang boleh diubah pengguna ada di kelas Parameter."""

from dataclasses import dataclass, field

JENIS = ("KIRIM", "TERIMA")

# Kolom lawan (cabang di sisi seberang) untuk fitur kelangkaan cabang.
KOLOM_LAWAN = {"KIRIM": "CABANG TERIMA", "TERIMA": "CABANG KIRIM"}

KOLOM_ASAL = [
    "NO SHIPMENT", "TGL SHIPMENT", "CABANG KIRIM", "CABANG TERIMA", "TIPE TRANSAKSI", "PRINCIPAL",
    "PRODUCT CODE", "PRODUCT", "QTY", "UOM BDP", "HPC BDP", "TOTAL HPC BDP", "REFERENCE DOC",
    "nama_file_sumber",
]

FITUR_MODEL = [
    "z_log_qty_kelompok", "z_log_nilai_kelompok", "lr_qty_produk", "lr_hpc_produk",
    "log_n_baris_shipment", "z_log_nilai_shipment_kelompok", "porsi_nilai_baris", "kelangkaan_cabang",
]

KOLOM_AUDIT = [
    "audit_hpc_nol", "audit_lonjakan_harga", "audit_retur_tanpa_referensi",
    "audit_cabang_langka", "audit_shipment_kembar",
]
# Penanda "kuat": aturan yang hampir pasti layak diperiksa. Cabang langka hanya penanda lemah.
KOLOM_AUDIT_KUAT = [
    "audit_hpc_nol", "audit_lonjakan_harga", "audit_retur_tanpa_referensi", "audit_shipment_kembar",
]

URUTAN_PRIORITAS = ["HIGH", "MEDIUM", "LOW", "NORMAL"]

KAMUS_FITUR = [
    ("z_log_qty_kelompok", "baris", "QTY dibanding QTY biasa pada kelompok tipe transaksinya",
     "Ukuran QTY yang janggal untuk tipenya"),
    ("z_log_nilai_kelompok", "baris", "Nilai baris dibanding nilai biasa pada kelompok tipenya",
     "Nilai uang yang tidak biasa"),
    ("lr_qty_produk", "baris", "Selisih log QTY terhadap QTY biasa produk yang sama",
     "QTY yang tidak sesuai kebiasaan produk"),
    ("lr_hpc_produk", "baris", "Selisih log harga terhadap harga biasa produk yang sama",
     "Harga produk umumnya stabil; lonjakan layak dicurigai"),
    ("log_n_baris_shipment", "shipment", "log(1 + jumlah baris dalam shipment)",
     "Shipment yang terlalu besar atau kecil"),
    ("z_log_nilai_shipment_kelompok", "shipment", "Total nilai shipment dibanding shipment lain",
     "Shipment bernilai tidak biasa"),
    ("porsi_nilai_baris", "shipment", "Nilai baris dibagi total nilai shipment",
     "Satu baris mendominasi shipment"),
    ("kelangkaan_cabang", "cabang", "-log(porsi baris dengan cabang lawan itu)",
     "Rute pengiriman yang jarang terjadi"),
]


@dataclass
class Parameter:
    """Pengaturan yang boleh diubah. Nilai bawaan sama dengan yang dipakai pada penelitian."""

    persen_tinjau: float = 0.03          # porsi baris teratas yang masuk daftar tinjauan
    n_estimators: int = 300              # jumlah pohon Isolation Forest
    seed: int = 42
    k_lof: int = 20                      # jumlah tetangga LOF
    min_kelompok_baris: int = 30
    min_kelompok_shipment: int = 15
    min_ref_qty_produk: int = 4
    min_ref_qty_luas: int = 10
    batas_lonjakan_harga: float = 3.0
    batas_cabang_langka: float = 0.005
    persentil_nilai_kembar: float = 0.90
    hapus_duplikat_identik: bool = True
    batas_panjang_terpotong: dict = field(default_factory=lambda: {"PRINCIPAL": 20})
