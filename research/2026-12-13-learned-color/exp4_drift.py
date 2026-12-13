"""実験 5: 途中で照明が変わる流れと, ユーザーが直す回数.

v2_single の 34 枚を 2 つに分け, 前半の写真は照明 A, 後半の写真は照明 B の版を使って流す (途中で照明が変わる).
最初に照明 A で色ごとに 1 枚ずつ撮って合わせる. 更新はユーザーの直し (本当の色) を使う.
  all       : 直したチップをすべて覚え続ける
  window    : 新しい 60 チップだけを覚える
  per_color : 色ごとに新しい N チップだけを覚える (単色の写真が続いても, 他の色を忘れない)
  recal     : 照明が変わったところで, もう一度色ごとに 1 枚撮って合わせ直す (覚えていたものは捨てる)
出すもの: 変わる前, 変わった直後の 5 枚, その後の正答率と, ユーザーが直したチップの数 (= 誤りの数).

    ../../.venv/bin/python exp4_drift.py > out/exp4.txt
"""

import os

import numpy as np

from lib import Gaussian, K, load, split_images

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 20))
PAIRS = [("none", "flat"), ("flat", "none"), ("warm", "cool"), ("none", "mixed")]


def fit(X, y):
    return Gaussian(shrink=0.3, fallback="refs").fit(np.array(X), np.array(y))


def keep(Xa, ya, mode, n):
    if mode == "window":
        return Xa[-60:], ya[-60:]
    if mode == "per_color":
        ya_arr = np.array(ya)
        idx = sorted(i for c in range(K) for i in np.where(ya_arr == c)[0][-n:])
        return [Xa[i] for i in idx], [ya[i] for i in idx]
    return Xa, ya


RECENT = 5  # 何枚前までに見た色を「今の照明で見た色」とするか


def fit_propagate(store, t_now):
    """色ごとに新しい 10 チップで正規分布を作り, 最近見ていない色の中心を, 最近見た色のずれから動かす.

    store: 色 -> [(特徴, 写真の番号)].
    最近見た色 (アンカー) ごとに, それより前の中心 (古い) と最近の中心 (新しい) を比べ, ずれを 1 次変換
    (単位に寄せる ridge 付き. アンカーが 3 色未満なら平行移動だけ) で表して, 古い色に当てはめる.
    """
    Xa, ya = [], []
    for c, items in store.items():
        for x, _ in items[-10:]:
            Xa.append(x)
            ya.append(c)
    clf = fit(Xa, ya)
    old, new, stale = [], [], []
    for c, items in store.items():
        recent = [x for x, t in items if t >= t_now - RECENT]
        before = [x for x, t in items if t < t_now - RECENT]
        if recent and before:
            old.append(np.mean(before[-10:], 0))
            new.append(np.mean(recent, 0))
        elif not recent:
            stale.append(c)
    if not old or not stale:
        return clf
    old, new = np.array(old), np.array(new)
    if len(old) >= 3:
        A = np.c_[old, np.ones(len(old))]
        I = np.r_[np.eye(3), np.zeros((1, 3))]
        lam = np.diag([30.0, 30.0, 30.0, 0.0])
        M = np.linalg.solve(A.T @ A + lam, A.T @ new + lam @ I)
        for c in stale:
            clf.mu[c] = np.r_[clf.mu[c], 1.0] @ M
    else:
        shift = (new - old).mean(0)
        for c in stale:
            clf.mu[c] = clf.mu[c] + shift
    return clf


def main():
    data = {t: load(os.path.join(HERE, "chips.npz" if t == "none" else f"chips_{t}.npz"))
            for t in {p for pair in PAIRS for p in pair}}
    env = os.environ.get("ENV", "v2_single")
    strat, ncal = (True, 1) if env == "v2_single" else (False, 3)
    e = list(data["none"]["envs"]).index(env)
    print(f"R={R}. {env}. 値: 正答率 (変わる前 / 変わった直後 5 枚 / その後), 直した数の合計")
    for a, b in PAIRS:
        print(f"\n## 照明 {a} → {b}")
        for mode, n in [("all", 0), ("window", 0), ("per_color", 10), ("per_color", 20), ("recal", 0),
                        ("propagate", 0), ("static", 0)]:
            res = []
            for rep in range(R):
                rng = np.random.default_rng(rep)
                calib, test = split_images(data[a], e, ncal, rng, strat)
                stream = rng.permutation(test)
                half = len(stream) // 2
                L = data[a]["label"]
                mc = np.isin(data[a]["img"], calib) & (L >= 0)
                Xa, ya = list(data[a]["wb"][mc]), list(L[mc])
                clf = fit(Xa, ya)
                store = {}
                for x, c in zip(Xa, ya):
                    store.setdefault(c, []).append((x, -100))
                hits, fixes = [], 0
                for i, img in enumerate(stream):
                    d = data[a] if i < half else data[b]
                    if mode == "recal" and i == half:
                        # 照明 B で色ごとに 1 枚撮り直す (流れの外の写真は使えないので, 合わせ用の写真の B 版を使う)
                        mc2 = np.isin(d["img"], calib) & (d["label"] >= 0)
                        Xa, ya = list(d["wb"][mc2]), list(d["label"][mc2])
                        clf = fit(Xa, ya)
                    m = (d["img"] == img) & (d["label"] >= 0)
                    pred = clf.predict(d["wb"][m])
                    ok = pred == d["label"][m]
                    hits.append(ok.mean())
                    fixes += (~ok).sum()
                    if mode == "propagate":
                        for x, c in zip(d["wb"][m], d["label"][m]):
                            store.setdefault(c, []).append((x, i))
                        clf = fit_propagate(store, i)
                    elif mode != "static":
                        Xa += list(d["wb"][m])
                        ya += list(d["label"][m])
                        Xa, ya = keep(Xa, ya, mode, n)
                        clf = fit(Xa, ya)
                res.append((np.mean(hits[:half]), np.mean(hits[half:half + 5]), np.mean(hits[half + 5:]), fixes))
            r = np.array(res).mean(0)
            label = f"{mode}{n if n else ''}"
            print(f"  {label:<12} 前 {r[0]:.3f}  直後 {r[1]:.3f}  その後 {r[2]:.3f}  直した数 {r[3]:.1f}", flush=True)


if __name__ == "__main__":
    main()
