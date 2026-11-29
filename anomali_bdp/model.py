"""Tahap 3: model deteksi anomali (Isolation Forest sebagai metode utama, LOF sebagai pembanding)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from .config import FITUR_MODEL, KOLOM_AUDIT_KUAT, Parameter
from .fitur import z_robust


def skor_if(X, seed, n_estimators=300):
    """Skor Isolation Forest, searah: makin besar makin janggal."""
    model = IsolationForest(n_estimators=n_estimators, max_samples="auto", contamination="auto", random_state=seed)
    model.fit(X)
    return -model.score_samples(X)


def skor_lof(X, k):
    """Skor LOF, searah: makin besar makin janggal. Memakai RobustScaler karena LOF berbasis jarak."""
    k = max(2, min(k, len(X) - 1))
    X_skala = RobustScaler().fit_transform(X)
    model = LocalOutlierFactor(n_neighbors=k, contamination="auto")
    model.fit(X_skala)
    return -model.negative_outlier_factor_


def peringkat(skor):
    """Peringkat 1 = paling janggal."""
    return pd.Series(skor).rank(ascending=False, method="first").astype(int).to_numpy()


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def alasan_statistik(out, k=3):
    """Tiga fitur dengan penyimpangan terbesar (z-score robust). Penjelasan deskriptif, bukan sebab-akibat."""
    Z = np.column_stack([z_robust(out[f]) for f in FITUR_MODEL])
    urut = np.argsort(-np.abs(Z), axis=1)[:, :k]
    return ["; ".join(f"{FITUR_MODEL[j]} ({Z[i, j]:+.1f})" for j in urut[i]) for i in range(len(out))]


def jalankan_model(df: pd.DataFrame, param: Parameter | None = None) -> pd.DataFrame:
    """Beri skor IF dan LOF pada setiap baris, tandai daftar tinjauan teratas, dan susun alasan statistik."""
    param = param or Parameter()
    X = df[FITUR_MODEL].to_numpy(dtype=float)
    n = int(np.ceil(param.persen_tinjau * len(df)))
    out = df.copy()
    out["skor_if"] = skor_if(X, param.seed, param.n_estimators)
    out["skor_lof"] = skor_lof(X, param.k_lof)
    for m in ("if", "lof"):
        out[f"rank_{m}"] = peringkat(out[f"skor_{m}"])
        out[f"top_{m}"] = out[f"rank_{m}"] <= n
    out["audit_kuat"] = out[KOLOM_AUDIT_KUAT].any(axis=1)
    out["alasan_statistik"] = alasan_statistik(out)

    sumber = pd.Series("", index=out.index)
    for kolom, label in [("top_if", "IF"), ("top_lof", "LOF"), ("audit_kuat", "Audit")]:
        sumber = pd.Series(np.where(out[kolom], np.where(sumber == "", label, sumber + "+" + label), sumber),
                           index=out.index)
    out["sumber_tinjau"] = sumber
    return out


def uji_stabilitas(df: pd.DataFrame, out: pd.DataFrame, param: Parameter | None = None, n_seed: int = 10):
    """Jalankan IF dengan beberapa seed; bandingkan dengan run utama (Spearman dan Jaccard)."""
    param = param or Parameter()
    X = df[FITUR_MODEL].to_numpy(dtype=float)
    n = int(np.ceil(param.persen_tinjau * len(df)))
    top_utama = set(out.index[out["top_if"]])
    baris = []
    for s in range(n_seed):
        skor = pd.Series(skor_if(X, s, param.n_estimators), index=out.index)
        baris.append({"seed": s, "spearman": skor.corr(out["skor_if"], method="spearman"),
                      "jaccard": jaccard(skor.nlargest(n).index, top_utama)})
    return pd.DataFrame(baris).set_index("seed")
