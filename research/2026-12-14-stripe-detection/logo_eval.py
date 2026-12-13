"""絵柄の下端から上の面の手前の縁を割り出して数える. 係数 kappa は写真の半分で決め, 残りで確かめる.

使い方: python logo_eval.py collect   (results/diag2.json を作る)
        python logo_eval.py eval      (分け方を変えて 20 回試す)
"""
import sys, csv, json, random, collections, numpy as np
from common import load

def count_cut(r, kappa, fill, smax=9.0):
    T, seq = r["T"], r["seq"]
    if r["logo_len"] < 1.5 * T or r["s_logo"] > smax:  # 絵柄が見えない, または縞の繰り返しがある (側面): 切らない
        return r["n"]
    yf = r["logo_bot"] + kappa * (r["logo_bot"] - r["logo_top"])
    n, last = 0, seq[0] if seq else None
    for a, b in zip(seq, seq[1:]):
        if b < yf - 0.5 * T: break
        n += max(1, round((a - b) / T)); last = b
    if fill and last is not None and last - yf > 0.5 * T:
        n += round((last - yf) / T)
    return n

if __name__ == "__main__":
    if sys.argv[1] == "collect":
        import count as C
        from concurrent.futures import ProcessPoolExecutor
        ang = {r["name"]: r["angle"] for r in csv.DictReader((l for l in open("angles.tsv") if not l.startswith("#")), delimiter="\t")}
        rows = []
        for key in ("free", "yoko", "far"):
            data = load(key)
            jobs = [(p, b) for n, p, t, bs in data for b in bs]
            with ProcessPoolExecutor(4) as ex: res = iter(list(ex.map(C.diag2, jobs)))
            for n, p, t, bs in data:
                rows.append(dict(name=n, key=key, truth=t, angle=ang.get(n, key), stacks=[next(res) for _ in bs]))
        json.dump(rows, open("results/diag2.json", "w"))
    else:
        rows = json.load(open("results/diag2.json"))
        grid = [(k, sm) for k in np.round(np.arange(-0.2, 0.31, 0.05), 2) for sm in (0.1, 0.2, 0.3, 0.4, 0.5, 9.0)]
        def acc(rs, g, fill): return np.mean([sorted(count_cut(s, g[0], fill, g[1]) for s in r["stacks"]) == r["truth"] for r in rs])
        free = [r for r in rows if r["key"] == "free"]
        for fill in (False, True):
            res = collections.defaultdict(list); ks = []
            for seed in range(20):
                rnd = random.Random(seed); idx = list(range(len(free))); rnd.shuffle(idx)
                tr = [free[i] for i in idx[:70]]; te = [free[i] for i in idx[70:]]
                g = max(grid, key=lambda g: acc(tr, g, fill)); ks.append(g)
                for a in ("side", "slight", "top"):
                    res[a].append(acc([r for r in te if r["angle"] == a], g, fill))
                res["all"].append(acc(te, g, fill))
            print(f"fill={fill} 選ばれた (kappa, 繰り返しの上限): {collections.Counter(ks).most_common(3)}")
            print("  確認用の半分の正答率 (平均 ± 標準偏差): " + "  ".join(f"{a}:{np.mean(v):.1%}±{np.std(v):.1%}" for a, v in res.items()))
            gg = collections.Counter(ks).most_common(1)[0][0]
            for key in ("yoko", "far"):
                print(f"  {key} {gg}: {acc([r for r in rows if r['key'] == key], gg, fill):.1%}")
