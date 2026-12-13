"""実験 8: 明るさの誤り (灰と黒, 青と黒) に, 特徴を足すと効くか.
特徴: wb の中央値 (3) に, 画素の標本 (64) から求めた L の 10%, 90% 分位点と a, b の 75% 分位点 の幅などを足す.
v2_single (色ごとに 1 枚で合わせる, 全色がそろう) と v1_multi (全色がそろった分け方だけ) で比べる.
分類は QDA (共分散は全体で共有したものに 0.3 寄せる, 対角に reg). 写っていない色の補完はしない.
    ../../.venv/bin/python exp7_features.py > out/exp7.txt
"""
import os
import numpy as np
from lib import load, scores, split_images, K

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 50))


def feats(d, kind):
    med = d["wb"].copy()
    med[:, 0] *= 0.5
    p = d["pix_wb"]
    L10, L90 = np.percentile(p[:, :, 0], 10, 1), np.percentile(p[:, :, 0], 90, 1)
    chroma = np.hypot(p[:, :, 1], p[:, :, 2])
    C75 = np.percentile(chroma, 75, 1)
    if kind == "med":
        return med
    if kind == "med+L10":
        return np.c_[med, 0.5 * L10]
    if kind == "med+L10+L90":
        return np.c_[med, 0.5 * L10, 0.5 * L90]
    if kind == "med+C75":
        return np.c_[med, C75]
    if kind == "med+L10+C75":
        return np.c_[med, 0.5 * L10, C75]


def qda(Xc, yc, Xt, shrink=0.3, reg=4.0):
    D = Xc.shape[1]
    mus, res, covs = {}, [], {}
    for c in np.unique(yc):
        m = yc == c
        mus[c] = Xc[m].mean(0)
        res.append(Xc[m] - mus[c])
        if m.sum() > D:
            covs[c] = np.cov(Xc[m].T)
    R_ = np.concatenate(res)
    pooled = R_.T @ R_ / max(len(R_) - 1, 1) + reg * np.eye(D)
    cls = sorted(mus)
    ll = []
    for c in cls:
        S = pooled if c not in covs else (1 - shrink) * (covs[c] + reg * np.eye(D)) + shrink * pooled
        Di = Xt - mus[c]
        ll.append(-0.5 * (np.einsum("ni,ij,nj->n", Di, np.linalg.inv(S), Di) + np.linalg.slogdet(S)[1]))
    return np.array(cls)[np.argmax(ll, 0)]


def main():
    kinds = ["med", "med+L10", "med+L10+L90", "med+C75", "med+L10+C75"]
    print(f"R={R}. チップの正答率 (括弧は, 灰・黒・青のどうしの取り違えの数の平均)")
    for light in ["none", "flat", "grad"]:
        d = load(os.path.join(HERE, "chips.npz" if light == "none" else f"chips_{light}.npz"))
        envs = list(d["envs"])
        print(f"\n## 照明: {light}")
        for env, strat, n in [("v2_single", True, 1), ("v2_single", True, 3), ("v1_multi", False, 8)]:
            e = envs.index(env)
            res = {k: [] for k in kinds}
            for rep in range(R * 3):
                rng = np.random.default_rng(rep)
                calib, test = split_images(d, e, n, rng, strat)
                mc = np.isin(d["img"], calib) & (d["label"] >= 0)
                mt = np.isin(d["img"], test) & (d["label"] >= 0)
                if len(np.unique(d["label"][mc])) < K:
                    continue  # 全色がそろった分け方だけ
                if len(res["med"]) >= R:
                    break
                for k in kinds:
                    X = feats(d, k)
                    p = qda(X[mc], d["label"][mc], X[mt])
                    y = d["label"][mt]
                    dark = np.isin(y, [1, 3, 4]) & np.isin(p, [1, 3, 4]) & (p != y)
                    res[k].append((scores(d, mt, p)[0], dark.sum()))
            line = f"  {env}/{n} (分け方 {len(res['med'])})"
            print(line + "".join(f"  {k}: {np.mean([a for a, _ in v]):.3f}({np.mean([b for _, b in v]):.1f})"
                                 for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
