"""results/diag.json から, 形の比 K = 厚さ/直径 を使う 2 つの数え方を比べる.

(A) cut: 上の面が占める高さ W*sin(e) より下にある境目だけを数える
(B) closed: (H/W - sin e) / (T/W) で枚数を計算する
"""
import json, sys, collections, numpy as np
K = float(sys.argv[1]) if len(sys.argv) > 1 else 0.087
rows = json.load(open("results/diag.json"))
def geo(r):
    c = min(1.0, r["T"] / r["W"] / K); sn = np.sqrt(1 - c * c)
    ycut = r["top"] + r["W"] * sn
    seq = r["seq"]
    # 下から数えて, 境目が ycut - 0.5T より下にある間だけ数える
    n_cut = 0
    for a, b in zip(seq, seq[1:]):
        if b < ycut - 0.5 * r["T"]: break
        n_cut += round((a - b) / r["T"])
    H = r["bottom"] - r["top"]
    n_closed = round((H / r["W"] - sn) / (r["T"] / r["W"]))
    return n_cut, n_closed
for a in ("yoko", "side", "slight", "top"):
    rs = [r for r in rows if r["angle"] == a]
    ok = collections.Counter()
    for r in rs:
        nc, nf = geo(r)
        ok["chain"] += r["n"] == r["truth"]; ok["cut"] += nc == r["truth"]; ok["closed"] += nf == r["truth"]
    print(f"{a:7s} n={len(rs):3d}  chain:{ok['chain']:3d}  cut:{ok['cut']:3d}  closed:{ok['closed']:3d}")
