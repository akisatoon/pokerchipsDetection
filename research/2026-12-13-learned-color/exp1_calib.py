"""実験 1, 2: 1 つの照明環境の中で, 数枚の写真で合わせ, 残りの写真で正答率を測る.

写真単位でランダムに分け (同じ写真は両方に入らない), 分け方を R 回変えて平均と幅を出す.
v2_single は 1 枚 1 色なので, 色ごとに n 枚ずつ選ぶ (層別).

    ../../.venv/bin/python exp1_calib.py > out/exp1.txt
"""

import os
import sys

import numpy as np

from lib import (Fixed, Gaussian, KMeansNamed, KNN, AffineToRefs, NearestCentroid, load, scores,
                 split_images)

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 50))

METHODS = {
    "fixed(今の考え方)": lambda: Fixed(),
    "最近傍の中心": lambda: NearestCentroid(),
    "kNN(k=1)": lambda: KNN(1),
    "kNN(k=3)": lambda: KNN(3),
    "正規分布(LDA寄り)": lambda: Gaussian(shrink=1.0),
    "正規分布(QDA寄り)": lambda: Gaussian(shrink=0.3),
    "1次変換+固定基準色": lambda: AffineToRefs(),
    "k-means+人が名付け": lambda: KMeansNamed("user"),
    "k-means+自動名付け": lambda: KMeansNamed("auto"),
    "k-means+自動(変換)": lambda: KMeansNamed("affine"),
}
SETTINGS = [("v2_single", True, [1, 2, 3]), ("v2_far", False, [1, 2, 3]), ("v1_multi", False, [1, 2, 3, 5])]
FEATS = sys.argv[1:] or ["raw", "bright", "wb"]


def main():
    data = load(os.path.join(HERE, "chips.npz"))
    envs = list(data["envs"])
    for env, strat, ns in SETTINGS:
        e = envs.index(env)
        for n in ns:
            print(f"\n## {env}  合わせる写真: {'色ごとに ' if strat else ''}{n} 枚  (R={R})")
            print(f"{'やり方':<22}" + "".join(f"{f:>22}" for f in FEATS))
            res = {}
            for rep in range(R):
                rng = np.random.default_rng(rep)
                calib, test = split_images(data, e, n, rng, strat)
                mc = np.isin(data["img"], calib) & (data["label"] >= 0)
                mt = np.isin(data["img"], test) & (data["label"] >= 0)
                for feat in FEATS:
                    X = data[feat]
                    for name, mk in METHODS.items():
                        if name.startswith("fixed") and feat != "wb":
                            continue
                        clf = mk()
                        if hasattr(clf, "rng"):
                            clf.rng = np.random.default_rng(rep)
                        clf.fit(X[mc], data["label"][mc])
                        acc, sacc, _ = scores(data, mt, clf.predict(X[mt]))
                        res.setdefault((name, feat), []).append((acc, sacc))
            for name in METHODS:
                line = f"{name:<22}"
                for feat in FEATS:
                    v = res.get((name, feat))
                    if v is None:
                        line += f"{'-':>22}"
                    else:
                        a = np.array(v)
                        line += f"{a[:, 0].mean():>9.3f}±{a[:, 0].std():.3f} s{a[:, 1].mean():.2f}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
