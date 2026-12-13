"""実験 6: 正解なし (ユーザーが色を教えない) で, その場の照明に合わせる.

合わせる写真のチップの色を使わず, 特徴だけで中心を動かす.
  fixed      : 今の考え方 (固定の基準色)
  km_refs    : k-means の初期値を固定の基準色にし, 合わせる写真のチップで k-means を回す (グループ = 色のまま)
  km_refs_tr : 同じことをテストの写真そのものでも行う (撮った写真をためていく使い方. 正解は使わない)
  aff_em     : 「最も近い基準色を仮の色にする → その仮の色で環境の 1 次変換を求める → 変換して付け直す」を繰り返す
  km_free    : 初期値なしの k-means + 自動名付け (exp1 と同じ. 比べ用)
合わせる写真: v2_single は色ごとに 1 枚 (ただし色は使わない), 他は 3 枚. それと, 合わせる写真を倍に増やした場合.

    ../../.venv/bin/python exp5_unsup.py > out/exp5.txt
"""

import os

import numpy as np

from lib import REFS, AffineToRefs, Fixed, KMeansNamed, load, scale, scores, split_images

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 30))
LIGHTS = ["none", "warm", "flat", "mixed", "grad"]
ENVS = [("v2_single", True, 1), ("v2_single", True, 2), ("v2_far", False, 3), ("v1_multi", False, 3),
        ("v1_multi", False, 6)]
W_L = 0.5


def km_from_refs(X, iters=30, min_count=3):
    """初期値を基準色にした k-means. 中心を返す. チップが少ない色は基準色のまま."""
    c = REFS.astype(float).copy()
    Xs = scale(X, W_L)
    for _ in range(iters):
        a = ((Xs[:, None] - scale(c, W_L)[None]) ** 2).sum(-1).argmin(1)
        nc = np.array([X[a == j].mean(0) if (a == j).sum() >= min_count else c[j] for j in range(len(c))])
        if np.allclose(nc, c):
            break
        c = nc
    return c


def aff_em(X, iters=10):
    """仮の色で 1 次変換を求めて付け直す, を繰り返す. 変換 (4x3) を返す."""
    M = np.r_[np.eye(3), np.zeros((1, 3))]
    for _ in range(iters):
        Z = np.c_[X, np.ones(len(X))] @ M
        y = Fixed(W_L).predict(Z)
        M = AffineToRefs(W_L, ridge=1.0).fit(X, y).M
    return M


def nearest(c, X):
    return ((scale(X, W_L)[:, None] - scale(c, W_L)[None]) ** 2).sum(-1).argmin(1)


def main():
    print(f"R={R}. チップの正答率 (平均). 合わせる写真の正解の色は使わない")
    for light in LIGHTS:
        data = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        envs = list(data["envs"])
        print(f"\n## 照明: {light}")
        print(f"{'やり方':<14}" + "".join(f"{e + '/' + str(n):>14}" for e, _, n in ENVS))
        rows = {}
        for env, strat, n in ENVS:
            e = envs.index(env)
            for rep in range(R):
                rng = np.random.default_rng(rep)
                calib, test = split_images(data, e, n, rng, strat)
                mc = np.isin(data["img"], calib) & (data["label"] >= 0)
                mt = np.isin(data["img"], test) & (data["label"] >= 0)
                X = data["wb"]
                preds = {
                    "fixed": Fixed(W_L).predict(X[mt]),
                    "km_refs": nearest(km_from_refs(X[mc]), X[mt]),
                    "km_refs_tr": nearest(km_from_refs(np.r_[X[mc], X[mt]]), X[mt]),
                    "aff_em": Fixed(W_L).predict(np.c_[X[mt], np.ones(mt.sum())] @ aff_em(X[mc])),
                }
                km = KMeansNamed("auto", k=len(np.unique(data["label"][mc])), seed=rep).fit(X[mc], data["label"][mc])
                preds["km_free"] = km.predict(X[mt])
                for k, p in preds.items():
                    rows.setdefault(k, {}).setdefault((env, n), []).append(scores(data, mt, p)[0])
        for k, v in rows.items():
            print(f"{k:<14}" + "".join(f"{np.mean(v[(e, n)]):>14.3f}" for e, _, n in ENVS), flush=True)


if __name__ == "__main__":
    main()
