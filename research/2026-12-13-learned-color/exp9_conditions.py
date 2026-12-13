"""実験 10: kNN の精度が上がる条件, 下がる条件を調べる (2026-12-13 夜の追加の依頼. 標準プラン).

比べるもの (用語は README の「用語」):
  アプリ   : CLI (core) が出した色そのもの. 画素の多数決. 学習データを使わない
  今の判定 : 研究の版 (チップの中央値を最も近い固定の基準色に). 学習データを使わない
  中心     : 学習データの色ごとの平均に最も近い色
  kNN      : k=1, 5, 9 と, 距離で重みを付けた k=5 (w5)
特徴は wb (今の core と同じ補正) の Lab の中央値. L の重み 0.5. 写真単位で学習とテストを分ける.

節:
  Q1 学習データに全色がそろったときと, 欠けたときの差 (アプリとの勝ち負け)
  Q2 色ごとのチップの数を変えたとき (学習曲線). チップを別々の写真から取るか, 1 枚の写真から取るか
  Q3 色の偏り: 1 色だけ少なくしたとき, その色が当たる割合
  Q4 単色と複数色: 色の境目のチップと内側のチップ. 学習データを単色だけ / 複数色だけにしたとき
  Q5 データセットの枚数: v2_single を間引いて, 同じ環境の中で分けたとき
  Q6 チップの正答率とスタックの正答率がずれる理由: 誤りがスタックにどう散らばるか

    ../../.venv/bin/python exp9_conditions.py > out/exp9.txt
"""

import os
from collections import defaultdict

import numpy as np

from exp8_knn import KNNWeighted, half_split
from lib import COLORS, K, Fixed, KNN, NearestCentroid, load

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 50))
ENVS = ["v2_single", "v2_far", "v1_multi"]
W_L = 0.5

D = load(os.path.join(HERE, "chips.npz"))
X, Y, BASE = D["wb"], D["label"], D["base"]
ENV_ID = {e: list(D["envs"]).index(e) for e in ENVS}
LABELED = Y >= 0

LEARNED = {
    "中心": lambda: NearestCentroid(W_L, fallback="refs"),
    "kNN k=1": lambda: KNN(1, W_L),
    "kNN k=5": lambda: KNN(5, W_L),
    "kNN k=9": lambda: KNN(9, W_L),
    "kNN w5": lambda: KNNWeighted(5, W_L),
}
ALL = ["アプリ", "今の判定"] + list(LEARNED)


def predict(name, tr_idx, te_idx):
    if name == "アプリ":
        return BASE[te_idx]
    if name == "今の判定":
        return Fixed(W_L).predict(X[te_idx])
    return LEARNED[name]().fit(X[tr_idx], Y[tr_idx]).predict(X[te_idx])


def stack_acc(te_idx, pred):
    ok = pred == Y[te_idx]
    st = D["stack"][te_idx]
    return float(np.mean([ok[st == s].all() for s in np.unique(st)]))


def idx_of(imgs):
    return np.where(np.isin(D["img"], imgs) & LABELED)[0]


def pooled_split(rng):
    tr, te = [], []
    for e in ENVS:
        a, b = half_split(D, ENV_ID[e], rng)
        tr += list(a)
        te += list(b)
    return idx_of(tr), idx_of(te)


def fmt(v):
    return f"{np.mean(v):.3f}" if len(v) else "  -  "


# ---- Q1 ----------------------------------------------------------------------
def q1():
    print("\n## Q1 学習データに全色がそろったとき / 欠けたとき (学習 50% / テスト 50%, 分け方 200 回)")
    print("そろった = テストに出る色がすべて学習データにもある. 値はチップの正答率 [スタックの正答率]")
    print("kNN k=5 対 アプリ: 勝ち / 引き分け / 負け は, 分け方ごとのチップの正答率で比べた回数")
    for scope in ENVS + ["全環境"]:
        res = {True: defaultdict(list), False: defaultdict(list)}
        wl = {True: [0, 0, 0], False: [0, 0, 0]}
        for rep in range(200):
            rng = np.random.default_rng(rep)
            if scope == "全環境":
                tr, te = pooled_split(rng)
            else:
                a, b = half_split(D, ENV_ID[scope], rng)
                tr, te = idx_of(a), idx_of(b)
            cov = set(Y[te]) <= set(Y[tr])
            accs = {}
            for name in ALL:
                p = predict(name, tr, te)
                accs[name] = (p == Y[te]).mean()
                res[cov][name].append((accs[name], stack_acc(te, p)))
            diff = accs["kNN k=5"] - accs["アプリ"]
            wl[cov][0 if diff > 1e-9 else (1 if abs(diff) <= 1e-9 else 2)] += 1
        for cov in [True, False]:
            n = len(res[cov]["アプリ"])
            if not n:
                continue
            line = f"  {scope:<9} {'そろった' if cov else '欠けた  '} ({n:>3} 回)"
            for name in ALL:
                a = np.array(res[cov][name])
                line += f"  {name}: {a[:, 0].mean():.3f}[{a[:, 1].mean():.2f}]"
            print(line + f"  | kNN5 対 アプリ 勝{wl[cov][0]} 分{wl[cov][1]} 負{wl[cov][2]}", flush=True)


# ---- Q2 ----------------------------------------------------------------------
def sample_per_color(tr, n, rng, one_photo=False):
    out = []
    for c in range(K):
        ii = tr[Y[tr] == c]
        if not len(ii):
            continue
        if one_photo:
            # 1 枚の写真だけから n チップ (同じ写真のチップは似ているので, 多様性が低い)
            imgs = np.unique(D["img"][ii])
            ii = ii[D["img"][ii] == rng.choice(imgs)]
        out += list(rng.choice(ii, min(n, len(ii)), replace=False))
    return np.array(out)


def q2():
    print("\n## Q2 色ごとのチップの数 (全環境まとめて学習 50% / テスト 50%, 50 回)")
    print("学習データを色ごとに n チップに減らす. 別々 = 学習側の写真全体からランダム, 1枚 = 色ごとに 1 枚の写真だけから")
    ns = [1, 2, 3, 5, 10, 20, 40]
    names = ["中心", "kNN k=1", "kNN k=5", "kNN w5"]
    res = defaultdict(list)
    fixed_res = defaultdict(list)
    for rep in range(R):
        rng = np.random.default_rng(rep)
        tr, te = pooled_split(rng)
        for nm in ["アプリ", "今の判定"]:
            fixed_res[nm].append((predict(nm, tr, te) == Y[te]).mean())
        for mode in ["別々", "1枚"]:
            for n in ns + ["全部"]:
                if mode == "1枚" and n == "全部":
                    continue
                sub = tr if n == "全部" else sample_per_color(tr, n, rng, mode == "1枚")
                for nm in names:
                    res[(mode, n, nm)].append((predict(nm, sub, te) == Y[te]).mean())
    print(f"  学習しないもの: アプリ {fmt(fixed_res['アプリ'])}, 今の判定 {fmt(fixed_res['今の判定'])}")
    for mode in ["別々", "1枚"]:
        cols = ns + (["全部"] if mode == "別々" else [])
        print(f"  [{mode}] " + "".join(f"{'n=' + str(n):>9}" for n in cols))
        for nm in names:
            print(f"    {nm:<8}" + "".join(f"{np.mean(res[(mode, n, nm)]):>9.3f}" for n in cols), flush=True)


# ---- Q3 ----------------------------------------------------------------------
def q3():
    print("\n## Q3 色の偏り: 1 色だけチップを減らす (全環境まとめて, 他の色は 20 チップ, 30 回 x 7 色)")
    print("値: 減らした色の当たる割合 (再現率) / 他の色の正答率")
    names = ["中心", "kNN k=1", "kNN k=5", "kNN k=9", "kNN w5"]
    rs = [20, 10, 5, 3, 2, 1]
    res = defaultdict(list)
    for rep in range(30):
        rng = np.random.default_rng(rep)
        tr, te = pooled_split(rng)
        base = sample_per_color(tr, 20, rng)
        for target in range(K):
            if not (Y[te] == target).any():
                continue
            others = base[Y[base] != target]
            tgt_pool = base[Y[base] == target]
            for r in rs:
                sub = np.r_[others, rng.choice(tgt_pool, min(r, len(tgt_pool)), replace=False)]
                mt = Y[te] == target
                for nm in names:
                    p = predict(nm, sub, te)
                    res[(r, nm)].append(((p[mt] == target).mean(), (p[~mt] == Y[te][~mt]).mean()))
    print("  " + " " * 8 + "".join(f"{'減らした色=' + str(r):>16}" for r in rs))
    for nm in names:
        line = f"  {nm:<8}"
        for r in rs:
            a = np.array(res[(r, nm)])
            line += f"{a[:, 0].mean():>9.3f}/{a[:, 1].mean():.3f}"
        print(line, flush=True)


# ---- Q4 ----------------------------------------------------------------------
def boundary_mask(idx):
    """複数色のスタックで, 上か下のチップの正解の色が違うチップ."""
    out = np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        st, ch = D["stack"][i], D["chip"][i]
        m = (D["stack"] == st) & LABELED
        nb = Y[m & np.isin(D["chip"], [ch - 1, ch + 1])]
        out[j] = (nb != Y[i]).any()
    return out


def q4():
    print("\n## Q4 単色と複数色")
    print("(a) 複数色の環境 (v2_far, v1_multi) のテストのチップを, 色の境目 (上か下が別の色) と内側に分けた正答率")
    print("    全環境まとめて学習 50% / テスト 50%, 50 回")
    res = defaultdict(list)
    for rep in range(R):
        rng = np.random.default_rng(rep)
        tr, te = pooled_split(rng)
        multi = np.isin(D["env"][te], [ENV_ID["v2_far"], ENV_ID["v1_multi"]])
        te_m = te[multi]
        bd = boundary_mask(te_m)
        for nm in ALL:
            p = predict(nm, tr, te_m)
            ok = p == Y[te_m]
            res[(nm, "境目")].append((ok[bd].sum(), bd.sum()))
            res[(nm, "内側")].append((ok[~bd].sum(), (~bd).sum()))
    for nm in ALL:
        b = np.array(res[(nm, "境目")]).sum(0)
        i = np.array(res[(nm, "内側")]).sum(0)
        print(f"    {nm:<8} 境目 {b[0] / b[1]:.3f} (チップ {b[1] // R}/回)  内側 {i[0] / i[1]:.3f} (チップ {i[1] // R}/回)")

    print("(b) 学習データを 単色だけ (v2_single) / 複数色だけ (v2_far + v1_multi) にする. 色ごとのチップの数は同じにそろえる")
    print("    学習とテストは写真単位で 50% / 50% (50 回). 行: 学習データ, 列: テスト. kNN k=5 / 中心")
    tab = defaultdict(list)
    for rep in range(R):
        rng = np.random.default_rng(rep)
        tr, te = pooled_split(rng)
        single = tr[D["env"][tr] == ENV_ID["v2_single"]]
        multi = tr[D["env"][tr] != ENV_ID["v2_single"]]
        n = min(min((Y[single] == c).sum(), (Y[multi] == c).sum()) for c in range(K))
        srcs = {"単色だけ": sample_per_color(single, n, rng), "複数色だけ": sample_per_color(multi, n, rng)}
        tests = {"単色の写真": te[D["env"][te] == ENV_ID["v2_single"]],
                 "複数色の写真": te[D["env"][te] != ENV_ID["v2_single"]]}
        for sn, s in srcs.items():
            for tn, t in tests.items():
                for nm in ["kNN k=5", "中心"]:
                    tab[(sn, tn, nm)].append((predict(nm, s, t) == Y[t]).mean())
                tab[("n", "", "")].append(n)
    print(f"    色ごとのチップの数: 平均 {np.mean(tab[('n', '', '')]):.1f}")
    for sn in ["単色だけ", "複数色だけ"]:
        print(f"    学習={sn:<6}" + "".join(
            f"  テスト={tn}: {fmt(tab[(sn, tn, 'kNN k=5')])} / {fmt(tab[(sn, tn, '中心')])}"
            for tn in ["単色の写真", "複数色の写真"]))
    t = {tn: idx_of(np.unique(D["img"][(D["env"] == ENV_ID['v2_single']) == (tn == '単色の写真')]))
         for tn in ["単色の写真", "複数色の写真"]}
    print("    (比べ) アプリ: " + "  ".join(f"{tn} {(BASE[i] == Y[i]).mean():.3f}" for tn, i in t.items()))


# ---- Q5 ----------------------------------------------------------------------
def q5():
    print("\n## Q5 データセットの枚数: v2_single を写真 7 枚 (色ごとに 1 枚) / 14 枚 (色ごとに 2 枚) / 全部 (34 枚) に間引き,")
    print("その中で学習 50% / テスト 50% に分ける (色ごとに半分ずつ. 7 枚のときは 1 枚の色が学習側に入らないので, 色ごとに 1 枚を学習へ)")
    print("値: チップの正答率 [スタックの正答率], 学習のチップの数 (色ごとの平均). 100 回")
    e = ENV_ID["v2_single"]
    imgs_by_color = defaultdict(list)
    for i in np.unique(D["img"][(D["env"] == e) & LABELED]):
        imgs_by_color[Y[(D["img"] == i) & LABELED][0]].append(i)
    for per in [1, 2, 3, "全部"]:
        res = defaultdict(list)
        ntr = []
        for rep in range(100):
            rng = np.random.default_rng(rep)
            tr_i, te_i = [], []
            for c, imgs in imgs_by_color.items():
                pick = list(rng.permutation(imgs)) if per == "全部" else list(rng.choice(imgs, per + 1, replace=False))
                # per 枚を学習, 残りをテスト (per=1 なら 1 枚学習 1 枚テスト)
                k = len(pick) // 2 if per == "全部" else per
                tr_i += pick[:k]
                te_i += pick[k:] if per == "全部" else pick[k:k + 1]
            tr, te = idx_of(tr_i), idx_of(te_i)
            ntr.append(len(tr) / K)
            for nm in ALL:
                p = predict(nm, tr, te)
                res[nm].append(((p == Y[te]).mean(), stack_acc(te, p)))
        label = f"学習 色ごと{per}枚" if per != "全部" else "学習 半分 (17 枚)"
        print(f"  {label:<16} (学習チップ/色 {np.mean(ntr):5.1f})" + "".join(
            f"  {nm}: {np.mean([a for a, _ in res[nm]]):.3f}[{np.mean([b for _, b in res[nm]]):.2f}]" for nm in ALL),
            flush=True)


# ---- Q6 ----------------------------------------------------------------------
def q6():
    print("\n## Q6 誤りがスタックにどう散らばるか (学習 50% / テスト 50%, 50 回の合計)")
    print("誤りの数 / 誤りのあるスタックの数 / 誤りのあるスタック 1 つあたりの誤り / スタックの数")
    for scope in ["全環境", "v2_far", "v1_multi"]:
        print(f"  [{scope}]")
        agg = defaultdict(lambda: np.zeros(4))
        for rep in range(R):
            rng = np.random.default_rng(rep)
            if scope == "全環境":
                tr, te = pooled_split(rng)
            else:
                a, b = half_split(D, ENV_ID[scope], rng)
                tr, te = idx_of(a), idx_of(b)
            st = D["stack"][te]
            for nm in ["アプリ", "今の判定", "中心", "kNN k=1", "kNN k=5"]:
                err = predict(nm, tr, te) != Y[te]
                bad = [s for s in np.unique(st) if err[st == s].any()]
                agg[nm] += [err.sum(), len(bad), 0, len(np.unique(st))]
        for nm, v in agg.items():
            per = v[0] / v[1] if v[1] else 0
            print(f"    {nm:<8} 誤り {int(v[0]):>4}  誤りのあるスタック {int(v[1]):>4}  1 つあたり {per:5.2f}  "
                  f"スタック {int(v[3])}")


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["q1", "q2", "q3", "q4", "q5", "q6"]
    for p in parts:
        globals()[p]()
