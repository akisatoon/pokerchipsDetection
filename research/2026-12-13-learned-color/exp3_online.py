"""実験 4: 使いながら育てる (オンライン).

写真をランダムな順に 1 枚ずつ流し, 各写真を「その時点の分類器」で判定してから (先に判定して測る),
その写真のチップで分類器を更新する. 流す順は R 回変える.

始め方:
  calib  : 最初に写真を数枚撮って合わせてから流す (v2_single は色ごとに 1 枚, 他は 3 枚)
  cold   : 何も撮らずに, 固定の基準色から始める
  stale  : 別の環境 (v1_multi の普通の照明の全部) で合わせたものから始める (環境が変わったのに撮り直さない)
更新の仕方:
  static : 更新しない
  self   : 自分の判定を正解とみなして足す (自信のあるものだけ: 1 位と 2 位の距離の比が 0.6 未満)
  user   : ユーザーが誤りを直した結果 (= 本当の色) を足す
  window : user と同じだが, 新しい 60 チップだけを覚える (照明が変わっても古いものに引きずられない)

    ../../.venv/bin/python exp3_online.py > out/exp3.txt
"""

import os

import numpy as np

from lib import Gaussian, NearestCentroid, load, split_images

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 20))
LIGHTS = ["none", "flat", "mixed", "warm"]
ENVS = [("v2_single", True, 1), ("v1_multi", False, 3)]


def make():
    return Gaussian(shrink=0.3, fallback="refs")


def run(data, stream, init_X, init_y, mode):
    Xa, ya = list(init_X), list(init_y)
    clf = make().fit(np.array(Xa), np.array(ya)) if len(ya) else None
    hits = []
    X, Y = data["wb"], data["label"]
    for img in stream:
        m = (data["img"] == img) & (Y >= 0)
        if clf is None:
            from lib import Fixed
            pred = Fixed().predict(X[m])
        else:
            pred = clf.predict(X[m])
        hits.append((pred == Y[m]).astype(float))
        if mode == "static":
            continue
        if mode == "self":
            nc = NearestCentroid().fit(np.array(Xa), np.array(ya)) if len(ya) else None
            conf = nc.margin(X[m]) < 0.6 if nc else np.ones(m.sum(), bool)
            Xa += list(X[m][conf])
            ya += list(pred[conf])
        else:  # user, window
            Xa += list(X[m])
            ya += list(Y[m])
            if mode == "window":
                Xa, ya = Xa[-60:], ya[-60:]
        clf = make().fit(np.array(Xa), np.array(ya))
    return hits


def main():
    print(f"R={R}. 値はチップの正答率. 前半 / 後半 は流した写真の前半と後半 (後半が育ったあと)")
    stale_src = load(os.path.join(HERE, "chips.npz"))
    se = list(stale_src["envs"]).index("v1_multi")
    sm = (stale_src["env"] == se) & (stale_src["label"] >= 0)
    stale_X, stale_y = stale_src["wb"][sm], stale_src["label"][sm]
    for light in LIGHTS:
        data = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        envs = list(data["envs"])
        print(f"\n## 照明: {light}")
        for env, strat, n in ENVS:
            e = envs.index(env)
            print(f"  {env}")
            for start in ["calib", "cold", "stale"]:
                if start == "stale" and env == "v1_multi":
                    continue
                for mode in ["static", "self", "user", "window"]:
                    first, second = [], []
                    for rep in range(R):
                        rng = np.random.default_rng(rep)
                        calib, test = split_images(data, e, n, rng, strat)
                        if start == "calib":
                            mc = np.isin(data["img"], calib) & (data["label"] >= 0)
                            iX, iy = data["wb"][mc], data["label"][mc]
                        elif start == "stale":
                            iX, iy = stale_X, stale_y
                        else:
                            iX, iy = [], []
                            test = np.concatenate([calib, test])
                        stream = rng.permutation(test)
                        hits = run(data, stream, iX, iy, mode)
                        h = len(hits) // 2
                        first.append(np.concatenate(hits[:h]).mean())
                        second.append(np.concatenate(hits[h:]).mean())
                    print(f"    始め={start:<6} 更新={mode:<7} 前半 {np.mean(first):.3f}  後半 {np.mean(second):.3f}",
                          flush=True)


if __name__ == "__main__":
    main()
