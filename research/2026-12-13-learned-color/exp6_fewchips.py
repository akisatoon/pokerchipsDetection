"""実験 7: 色ごとに何チップあれば合わせられるか (見本のスタックを 1 回撮る使い方を模す).

v2_single で, 色ごとに 1 枚の写真を選び, その写真から k チップだけを使って合わせる. テストは残りの写真.
k=1 は「各色 1 チップずつ混ぜた 7 枚の見本のスタック」を 1 回撮るのに近い (ただし, 写真ごとの白の補正は元の写真のもの).
    ../../.venv/bin/python exp6_fewchips.py > out/exp6.txt
"""
import os
import numpy as np
from lib import Fixed, Gaussian, NearestCentroid, load, scores, split_images

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 50))
LIGHTS = ["none", "flat", "mixed", "grad"]
METHODS = {
    "fixed": lambda: Fixed(),
    "最近傍の中心": lambda: NearestCentroid(),
    "QDA(shrink0.3)": lambda: Gaussian(shrink=0.3),
    "QDA(shrink1=LDA)": lambda: Gaussian(shrink=1.0),
}


def main():
    print(f"R={R}. v2_single. チップの正答率 (括弧はスタックの色がすべて合う割合)")
    for light in LIGHTS:
        data = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        e = list(data["envs"]).index("v2_single")
        print(f"\n## 照明: {light}")
        print(f"{'やり方':<18}" + "".join(f"{'k=' + str(k):>14}" for k in [1, 2, 3, 5, 'all']))
        res = {}
        for rep in range(R):
            rng = np.random.default_rng(rep)
            calib, test = split_images(data, e, 1, rng, True)
            mt = np.isin(data["img"], test) & (data["label"] >= 0)
            for k in [1, 2, 3, 5, "all"]:
                idx = []
                for img in calib:
                    ii = np.where((data["img"] == img) & (data["label"] >= 0))[0]
                    idx += list(ii if k == "all" else rng.choice(ii, min(k, len(ii)), replace=False))
                idx = np.array(idx)
                for name, mk in METHODS.items():
                    clf = mk().fit(data["wb"][idx], data["label"][idx])
                    res.setdefault((name, k), []).append(scores(data, mt, clf.predict(data["wb"][mt]))[:2])
        for name in METHODS:
            line = f"{name:<18}"
            for k in [1, 2, 3, 5, "all"]:
                a = np.array(res[(name, k)])
                line += f"{a[:, 0].mean():>8.3f}({a[:, 1].mean():.2f})"
            print(line, flush=True)


if __name__ == "__main__":
    main()
