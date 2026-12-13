"""実験 3: 人工の照明の変化 (chips_<名前>.npz) で, 固定の判定と, その場で合わせる判定を比べる.

照明ごとに, 1 つの環境の中で写真単位でランダムに分けて合わせ, 残りで測る (R 回の平均).
合わせる写真: v2_single は色ごとに 1 枚 (7 枚), v2_far と v1_multi は 3 枚.

    ../../.venv/bin/python exp2_synth.py > out/exp2.txt
"""

import os
import sys

import numpy as np

from lib import Fixed, Gaussian, KMeansNamed, KNN, AffineToRefs, NearestCentroid, load, scores, split_images

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 30))
LIGHTS = ["none", "warm", "cool", "green", "dim", "bright", "grad", "mixed", "flat"]
ENVS = [("v2_single", True, 1), ("v2_far", False, 3), ("v1_multi", False, 3)]

METHODS = {
    "fixed(今の考え方)": ("wb", lambda: Fixed()),
    "中心/wb/補完=基準色": ("wb", lambda: NearestCentroid(fallback="refs")),
    "中心/wb/補完=変換": ("wb", lambda: NearestCentroid(fallback="affine")),
    "中心/raw/補完=変換": ("raw", lambda: NearestCentroid(fallback="affine")),
    "QDA/wb/補完=基準色": ("wb", lambda: Gaussian(shrink=0.3, fallback="refs")),
    "QDA/wb/補完=変換": ("wb", lambda: Gaussian(shrink=0.3, fallback="affine")),
    "QDA/raw/補完=変換": ("raw", lambda: Gaussian(shrink=0.3, fallback="affine")),
    "1次変換+基準色/wb": ("wb", lambda: AffineToRefs()),
    "kNN(k=1)/wb": ("wb", lambda: KNN(1)),
    "k-means+人が名付け/wb": ("wb", lambda: KMeansNamed("user")),
}


def main():
    names = sys.argv[1:] or list(METHODS)
    print(f"R={R}. 値はチップの正答率 (平均). 括弧はスタックの色がすべて合う割合")
    for light in LIGHTS:
        data = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        envs = list(data["envs"])
        print(f"\n## 照明: {light}")
        print(f"{'やり方':<24}" + "".join(f"{e:>16}" for e, _, _ in ENVS))
        res = {}
        for env, strat, n in ENVS:
            e = envs.index(env)
            for rep in range(R):
                rng = np.random.default_rng(rep)
                calib, test = split_images(data, e, n, rng, strat)
                mc = np.isin(data["img"], calib) & (data["label"] >= 0)
                mt = np.isin(data["img"], test) & (data["label"] >= 0)
                for name in names:
                    feat, mk = METHODS[name]
                    clf = mk()
                    if hasattr(clf, "rng"):
                        clf.rng = np.random.default_rng(rep)
                    X = data[feat]
                    clf.fit(X[mc], data["label"][mc])
                    acc, sacc, _ = scores(data, mt, clf.predict(X[mt]))
                    res.setdefault((name, env), []).append((acc, sacc))
        for name in names:
            line = f"{name:<24}"
            for env, _, _ in ENVS:
                a = np.array(res[(name, env)])
                line += f"{a[:, 0].mean():>10.3f}({a[:, 1].mean():.2f})"
            print(line, flush=True)


if __name__ == "__main__":
    main()
