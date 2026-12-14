"""Bài toán 2 (không giám sát) – khảo sát K-Means và GMM trên ORL thật (TV3).

Chạy từ thư mục gốc repository (sau khi TV1 đã tạo artifacts/):
    python -m src.run_clustering_tv3

Đầu vào: artifacts/X.npy (ảnh đã căn chỉnh + cân bằng sáng) và y.npy. Nhãn y CHỈ dùng để đánh giá
(Rand Index, ARI, Purity), không dùng khi huấn luyện. Vì vậy PCA fit trên toàn bộ 400 ảnh không gây
rò rỉ nhãn. LDA không được dùng ở bài toán này vì LDA cần nhãn.

Kết quả: results/clustering_*.csv và figures/clustering_*.png.
"""
from pathlib import Path
import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.dataset import load_processed_artifacts
from src.evaluation import adjusted_rand_index, purity_score, rand_index, silhouette_score
from src.features.lbp import LBPExtractor
from src.features.pca import PCA
from src.models.gmm import GMM
from src.models.kmeans import KMeans

RESULTS = Path("results")
FIGURES = Path(config.FIGURES_DIR)
SEEDS = (0, 1, 2, 3, 4)

def scores(Z, y, labels):
    return dict(silhouette=silhouette_score(Z, labels), rand=rand_index(y, labels),
                ari=adjusted_rand_index(y, labels), purity=purity_score(y, labels))

def build_features(X):
    """Ba loại đặc trưng đầu vào cho phân cụm."""
    lbp = LBPExtractor(config.IMG_SIZE, "uniform", (8, 8)).transform(X)       # histogram LBP u2, lưới 8x8
    return {"pixel": X, "lbp_u2": lbp, "lbp_u2_sqrt": np.sqrt(lbp)}           # sqrt = biến đổi Hellinger

def pca_cache(F, dims):
    full = PCA().fit(F)                                                        # fit một lần, cắt theo số chiều
    return {d: full.transform(F)[:, :d] for d in dims}

def survey_features(feats, y, d=50, k=40):
    """So sánh loại đặc trưng; trung bình ± độ lệch chuẩn qua 5 seed."""
    rows = []
    for name, F in feats.items():
        Z = PCA(d).fit_transform(F)
        for method in ("kmeans", "gmm-spherical", "gmm-diag"):
            per_seed = []
            for s in SEEDS:
                if method == "kmeans":
                    lab = KMeans(k, n_init=10, seed=s).fit_predict(Z)
                else:
                    lab = GMM(k, method.split("-")[1], n_init=2, seed=s).fit_predict(Z)
                per_seed.append(scores(Z, y, lab))
            df = pd.DataFrame(per_seed)
            rows.append(dict(feature=name, method=method, dim=d, k=k,
                             **{f"{c}_mean": df[c].mean() for c in df}, **{f"{c}_std": df[c].std(ddof=0) for c in df}))
    return pd.DataFrame(rows)

def survey_kmeans(Z, y, ks=(10, 20, 30, 40, 50, 60), inits=("kmeans++", "random")):
    rows = []
    for k, init in itertools.product(ks, inits):
        t = time.time()
        m = KMeans(k, init=init, n_init=10, seed=config.SEED).fit(Z)
        rows.append(dict(k=k, init=init, inertia=m.inertia_, n_iter=m.n_iter_, sec=time.time() - t,
                         **scores(Z, y, m.labels_)))
    return pd.DataFrame(rows)

def survey_gmm(Z, y, Ks=(20, 30, 40, 50, 60), cov_types=("spherical", "diag")):
    rows = []
    for K, ct in itertools.product(Ks, cov_types):
        t = time.time()
        g = GMM(K, ct, n_init=2, seed=config.SEED).fit(Z)
        rows.append(dict(K=K, cov=ct, loglik=g.loglik_, bic=g.bic_, n_params=g.n_params_, n_iter=g.n_iter_,
                         converged=g.converged_, sec=time.time() - t, **scores(Z, y, g.labels_)))
    return pd.DataFrame(rows)

def survey_dims(Zs, y, k=40, full_max_dim=10):
    """Ảnh hưởng số chiều PCA. GMM full chỉ chạy khi d nhỏ (cần d(d+1)/2 tham số mỗi thành phần)."""
    rows = []
    for d, Z in Zs.items():
        runs = {"kmeans": KMeans(k, n_init=10, seed=config.SEED).fit(Z)}
        for ct in ("spherical", "diag") + (("full",) if d <= full_max_dim else ()):
            runs[f"gmm-{ct}"] = GMM(k, ct, n_init=2, seed=config.SEED).fit(Z)
        for name, m in runs.items():
            rows.append(dict(dim=d, method=name, **scores(Z, y, m.labels_)))
    return pd.DataFrame(rows)

def plot_kmeans(df, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for init, g in df.groupby("init"):
        ax[0].plot(g.k, g.inertia, "o-", label=init)
        ax[1].plot(g.k, g.silhouette, "o-", label=init)
        ax[2].plot(g.k, g.ari, "o-", label=f"ARI ({init})")
        ax[2].plot(g.k, g.purity, "s--", label=f"Purity ({init})")
    ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].set(title="Silhouette", xlabel="k")
    ax[2].set(title="So với nhãn thật", xlabel="k")
    for a in (ax[0], ax[2]):
        a.legend(fontsize=7)
    for a in ax:
        a.axvline(40, color="gray", lw=0.8, ls=":")                           # số người thật
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_gmm(df, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for ct, g in df.groupby("cov"):
        ax[0].plot(g.K, g.bic, "o-", label=ct)
        ax[1].plot(g.K, g.ari, "o-", label=ct)
        ax[2].plot(g.K, g.purity, "o-", label=ct)
    ax[0].set(title="BIC (thấp hơn = tốt hơn)", xlabel="K")
    ax[1].set(title="ARI", xlabel="K")
    ax[2].set(title="Purity", xlabel="K")
    ax[0].legend()
    for a in ax:
        a.axvline(40, color="gray", lw=0.8, ls=":")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_dims(df, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for method, g in df.groupby("method"):
        ax[0].plot(g.dim, g.ari, "o-", label=method)
        ax[1].plot(g.dim, g.purity, "o-", label=method)
    ax[0].set(title="ARI theo số chiều PCA", xlabel="số chiều")
    ax[1].set(title="Purity theo số chiều PCA", xlabel="số chiều")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    A = load_processed_artifacts(config.ARTIFACTS_DIR)
    X, y = A["X"], A["y"]
    print(f"X {X.shape}, {len(np.unique(y))} người")
    feats = build_features(X)

    df = survey_features(feats, y)
    df.to_csv(RESULTS / "clustering_features.csv", index=False)
    print("\n== So sánh đặc trưng (PCA 50, k = K = 40; trung bình qua 5 seed) ==")
    print(df[["feature", "method", "ari_mean", "ari_std", "purity_mean", "silhouette_mean"]].round(3).to_string(index=False))

    best = "lbp_u2_sqrt"
    dims = (5, 10, 20, 30, 50, 80, 100)
    Zs = pca_cache(feats[best], dims)

    dk = survey_kmeans(Zs[50], y)
    dk.to_csv(RESULTS / "clustering_kmeans_k.csv", index=False)
    plot_kmeans(dk, FIGURES / "clustering_kmeans_k.png")
    print("\n== K-Means theo k ==")
    print(dk.round(3).to_string(index=False))

    dg = survey_gmm(Zs[30], y)
    dg.to_csv(RESULTS / "clustering_gmm_K.csv", index=False)
    plot_gmm(dg, FIGURES / "clustering_gmm_K.png")
    print("\n== GMM theo K (PCA 30) ==")
    print(dg.round(3).to_string(index=False))

    dd = survey_dims(Zs, y)
    dd.to_csv(RESULTS / "clustering_dims.csv", index=False)
    plot_dims(dd, FIGURES / "clustering_dims.png")
    print("\n== Số chiều PCA (k = K = 40) ==")
    print(dd.pivot(index="dim", columns="method", values="ari").round(3).to_string())

if __name__ == "__main__":
    main()