"""実験 6b: 正解なしの改良案.
  refs_z     : 基準色を, 合わせる写真のチップ全体の平均と標準偏差 (軸ごと) に合わせて伸縮し, k-means の初期値にする
  km_free_z  : 初期値なしの k-means のあと, グループの中心と基準色をそれぞれ標準化してから 1 対 1 に名付ける
  fit        : 合わせる写真のチップから, 最も近い基準色までの距離の平均 (固定の基準色の合い具合. 正解なしで測れる)
  switch     : fit がしきい値 T 以下なら fixed, 超えたら refs_z
    ../../.venv/bin/python exp5b_unsup.py > out/exp5b.txt
"""
import os
import numpy as np
from lib import REFS, Fixed, KMeansNamed, hungarian_small, kmeans, load, scale, scores, split_images
from exp5_unsup import km_from_refs, nearest, W_L

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 30))
LIGHTS = ["none", "warm", "cool", "dim", "flat", "mixed", "grad"]
ENVS = [("v2_single", True, 1), ("v2_far", False, 3), ("v1_multi", False, 6)]
T = float(os.environ.get("T", 8.0))


def fit_dist(X):
    d = np.sqrt(((scale(X, W_L)[:, None] - scale(REFS, W_L)[None]) ** 2).sum(-1)).min(1)
    return d.mean()


def refs_z(X):
    m, s = X.mean(0), X.std(0) + 1e-6
    rm, rs = REFS.mean(0), REFS.std(0)
    return (REFS - rm) / rs * s + m


def km_refs_z(X, iters=30):
    c = refs_z(X)
    for _ in range(iters):
        a = nearest(c, X)
        nc = np.array([X[a == j].mean(0) if (a == j).sum() >= 3 else c[j] for j in range(len(c))])
        if np.allclose(nc, c):
            break
        c = nc
    return c


def km_free_z(X, rng, k=7):
    cent, _, _ = kmeans(scale(X, W_L), k, rng)
    cent[:, 0] /= W_L
    z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-6)
    cost = ((z(cent)[:, None] - z(REFS)[None]) ** 2).sum(-1)
    names = hungarian_small(cost)
    return cent, names


def main():
    print(f"R={R}. チップの正答率. T={T}")
    fits = {}
    for light in LIGHTS:
        data = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        envs = list(data["envs"])
        print(f"\n## 照明: {light}")
        print(f"{'やり方':<12}" + "".join(f"{e + '/' + str(n):>14}" for e, _, n in ENVS))
        rows = {}
        for env, strat, n in ENVS:
            e = envs.index(env)
            for rep in range(R):
                rng = np.random.default_rng(rep)
                calib, test = split_images(data, e, n, rng, strat)
                mc = np.isin(data["img"], calib) & (data["label"] >= 0)
                mt = np.isin(data["img"], test) & (data["label"] >= 0)
                X = data["wb"]
                f = fit_dist(X[mc])
                fits.setdefault(light, []).append(f)
                kmf = KMeansNamed("auto", k=7, seed=rep).fit(X[mc], data["label"][mc])
                cz, nz = km_free_z(X[mc], np.random.default_rng(rep))
                preds = {
                    "fixed": Fixed(W_L).predict(X[mt]),
                    "km_free(k=7)": kmf.predict(X[mt]),
                    "refs_z": nearest(km_refs_z(X[mc]), X[mt]),
                    "km_free_z": nz[nearest(cz, X[mt])],
                }
                preds["switch"] = preds["fixed"] if f <= T else preds["refs_z"]
                for k, p in preds.items():
                    rows.setdefault(k, {}).setdefault((env, n), []).append(scores(data, mt, p)[0])
        for k, v in rows.items():
            print(f"{k:<12}" + "".join(f"{np.mean(v[(e, n)]):>14.3f}" for e, _, n in ENVS), flush=True)
    print("\n## 固定の基準色の合い具合 (fit) の分布: 照明ごとの 最小 / 中央 / 最大")
    for light, v in fits.items():
        print(f"  {light:<6} {np.min(v):6.1f} {np.median(v):6.1f} {np.max(v):6.1f}")


if __name__ == "__main__":
    main()
