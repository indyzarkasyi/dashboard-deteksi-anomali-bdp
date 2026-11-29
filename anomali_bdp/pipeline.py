"""Jalur utama: data mentah -> bersih -> fitur -> model -> prioritas."""

from dataclasses import dataclass, field

import pandas as pd

from .cleaning import bersihkan
from .config import JENIS, Parameter
from .fitur import bangun_fitur
from .model import jalankan_model
from .prioritas import tentukan_prioritas


@dataclass
class HasilPipeline:
    hasil: dict                      # {"KIRIM": DataFrame, "TERIMA": DataFrame} lengkap dengan skor dan prioritas
    log_cleaning: pd.DataFrame
    pemetaan: dict
    parameter: Parameter = field(default_factory=Parameter)

    def daftar_tinjau(self, jenis: str) -> pd.DataFrame:
        """Baris dengan prioritas HIGH/MEDIUM/LOW, diurutkan dari yang paling mendesak."""
        out = self.hasil[jenis]
        t = out[out["prioritas_label"].astype(str) != "NORMAL"].copy()
        t["_u"] = t["prioritas_label"].astype(str).map({"HIGH": 0, "MEDIUM": 1, "LOW": 2})
        return t.sort_values(["_u", "rank_if"]).drop(columns="_u")


def jalankan_pipeline(kirim_raw: pd.DataFrame, terima_raw: pd.DataFrame,
                      param: Parameter | None = None) -> HasilPipeline:
    """Jalankan seluruh analisis. Data mentah tidak diubah."""
    param = param or Parameter()
    data, log, pemetaan = bersihkan({"KIRIM": kirim_raw, "TERIMA": terima_raw}, param)
    hasil = {}
    for jenis in JENIS:
        fitur = bangun_fitur(data[jenis], jenis, param)
        hasil[jenis] = tentukan_prioritas(jalankan_model(fitur, param))
    return HasilPipeline(hasil=hasil, log_cleaning=log, pemetaan=pemetaan, parameter=param)
