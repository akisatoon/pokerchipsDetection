"""周期 T と箱の幅 W の比を集める (チップの形の比から角度を出せるかの確かめ). 結果は results/diag.json."""
import csv, json, numpy as np, count as C
from common import load
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    ang = {r["name"]: r["angle"] for r in csv.DictReader((l for l in open("angles.tsv") if not l.startswith("#")), delimiter="\t")}
    rows = []
    for key in ("free", "yoko"):
        data = [(n, p, t, b) for n, p, t, b in load(key) if len(b) == 1]
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(C.diag, [(p, b[0]) for n, p, t, b in data]))
        for (n, p, t, b), r in zip(data, res):
            r.update(name=n, truth=t[0], angle=ang.get(n, "yoko")); rows.append(r)
    json.dump(rows, open("results/diag.json", "w"))
    for a in ("yoko", "side", "slight", "top"):
        rs = [r for r in rows if r["angle"] == a and r["n"] == r["truth"]]
        q = [r["T"] / r["W"] for r in rs]
        if q: print(a, len(rs), "T/W (正しく数えたもの): 中央", round(float(np.median(q)), 4), "10-90%", np.round(np.percentile(q, [10, 90]), 4))
