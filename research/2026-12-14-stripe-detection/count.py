"""縞の境目から枚数を数える試作.

使い方: python count.py <方法> [データセット...]   (方法: center, register)
結果は results/<方法>_<データセット>.tsv に書き, 正答率を出す.
"""
import sys, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import load, HERE

TARGET_H = 800  # ROI をこの高さにそろえる
import os
FIXED_REF = os.environ.get("FIXED_REF", "1") == "1"  # 山の強さの基準を, 下半分の山の代表値に固定する
REF_PCT = float(os.environ.get("REF_PCT", "60"))


def prep(img, box):
    """ROI を切り出し, 高さ TARGET_H にそろえ, 明るさ L と色の濃さ C を返す."""
    x, y, w, h = box
    # 一番外の境目がプロファイルの端に落ちないよう, 上下に少し広げる
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    roi = img[y0:y1, x:x + w]
    s = TARGET_H / (y1 - y0)
    roi = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
    return lab[..., 0], np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)


def edge_map(L, C):
    """縦方向の境目の強さ. 白と色の切り替わりと暗い合わせ目の両方で強くなる."""
    Ls = cv2.GaussianBlur(L, (0, 0), 1.5); Cs = cv2.GaussianBlur(C, (0, 0), 1.5)
    gy = np.abs(cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)) + 0.7 * np.abs(cv2.Sobel(Cs, cv2.CV_32F, 0, 1, ksize=3))
    return gy


def strip_profiles(E, n_strips, frac):
    """真ん中の幅 frac の範囲を n_strips 本の縦の帯に分け, 帯ごとの縦のプロファイルを返す (n_strips x H)."""
    H, W = E.shape
    x0 = int(W * (0.5 - frac / 2)); x1 = int(W * (0.5 + frac / 2))
    edges = np.linspace(x0, x1, n_strips + 1).astype(int)
    return np.stack([E[:, a:max(b, a + 1)].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])])


def register(profs, max_shift):
    """真ん中の帯から外へ向かって, 隣の帯との相関がいちばん高くなる縦のずれを順に求め, そろえて足す."""
    n, H = profs.shape; c = n // 2
    shifts = np.zeros(n, int)
    for order in (range(c + 1, n), range(c - 1, -1, -1)):
        for i in order:
            prev = i - 1 if i > c else i + 1
            ref = np.roll(profs[prev], -shifts[prev])
            best, bs = -1e18, 0
            for d in range(-max_shift, max_shift + 1):
                v = np.dot(ref, np.roll(profs[i], -(shifts[prev] + d)))
                if v > best: best, bs = v, d
            shifts[i] = shifts[prev] + bs
    return sum(np.roll(profs[i], -shifts[i]) for i in range(n)) / n, shifts


def period(P, lo, hi):
    """自己相関の最初の山から周期 (1 枚の厚さ) を求める."""
    q = P - cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), 25).ravel()
    ac = np.correlate(q, q, "full")[len(q) - 1:]
    ac /= ac[0] + 1e-9
    seg = ac[lo:hi]
    # 最初に現れる十分高い局所最大
    for i in range(1, len(seg) - 1):
        if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.15:
            return lo + i
    return lo + int(np.argmax(seg))


def coherence(profs, shifts, T):
    """帯どうしのプロファイルが, その高さでどれだけ揃っているか (窓の中の相関の平均)."""
    A = np.stack([np.roll(profs[i], -shifts[i]) for i in range(len(profs))])
    A = A - cv2.blur(A, (int(2 * T) | 1, 1))
    m = A.mean(axis=0)
    k = (1, int(2 * T) | 1)
    num = cv2.blur(A * m[None, :], k[::-1]).mean(axis=0)
    den = np.sqrt(cv2.blur(A * A, k[::-1]).mean(axis=0) * cv2.blur((m * m)[None, :], k[::-1]).ravel() + 1e-9)
    return num / den


def count_from_profile(P):
    """プロファイルの山 (境目) のうち, 間隔がそろって続く一番長い列から枚数を出す."""
    H = len(P)
    T = period(P, H // 45, H // 3)
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), max(1.0, T / 8)).ravel()
    pk = [i for i in range(1, H - 1) if Ps[i] > Ps[i - 1] and Ps[i] >= Ps[i + 1]]
    # 近すぎる山は強いほうを残す
    pk.sort(key=lambda i: -Ps[i]); kept = []
    for i in pk:
        if all(abs(i - j) > 0.6 * T for j in kept): kept.append(i)
    kept.sort()
    if not kept: return 0, T, []
    thr = 0.25 * np.median([Ps[i] for i in kept])
    kept = [i for i in kept if Ps[i] > thr]
    # 間隔が T の 0.7〜1.45 倍で続く列 (2 倍前後の抜けは 2 枚と数える) を探す
    best = (0, [])
    for s in range(len(kept)):
        n = 0; seq = [kept[s]]
        for a, b in zip(kept[s:], kept[s + 1:]):
            g = (b - a) / T
            if 0.7 <= g <= 1.45: n += 1
            elif 1.6 <= g <= 2.4: n += 2
            else: break
            seq.append(b)
        if n > best[0]: best = (n, seq)
    return best[0], T, best[1]


def count_chain(P, rel=0.35):
    """一番下の強い境目から上へ, 周期の位置にある強い山をたどって枚数を出す.

    周期は ROI の下側 (必ず側面) から求める. 上の面の柄は山が弱く谷が浅いので, そこで止まる.
    """
    H = len(P)
    lower = P[int(H * 0.55):]
    T = float(period(lower, 8, max(10, len(lower) // 2)))
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), max(1.0, T / 8)).ravel()
    pk = [i for i in range(1, H - 1) if Ps[i] > Ps[i - 1] and Ps[i] >= Ps[i + 1]]
    if not pk: return 0, T, []
    def contrast(i):
        a = max(0, int(i - 0.5 * T)); b = min(H, int(i + 0.5 * T) + 1)
        return Ps[i] - 0.5 * (Ps[a:i + 1].min() + Ps[i:b].min())
    con = {i: contrast(i) for i in pk}
    bottom = [i for i in pk if i > H * 0.5]
    if not bottom: return 0, T, []
    ref = np.percentile([con[i] for i in bottom], REF_PCT)
    start = max(i for i in bottom if con[i] >= 0.4 * ref)
    seq, n, gaps = [start], 0, []
    cur = start
    while True:
        acc = ref if FIXED_REF else np.median([con[i] for i in seq])
        cand = [i for i in pk if cur - 1.4 * T <= i <= cur - 0.65 * T and con[i] >= rel * acc]
        step = 1
        if not cand:
            cand = [i for i in pk if cur - 2.4 * T <= i <= cur - 1.6 * T and con[i] >= 0.6 * acc]
            step = 2
        if not cand: break
        nxt = max(cand, key=lambda i: con[i])
        if step == 1: gaps.append(cur - nxt); T = 0.7 * T + 0.3 * (cur - nxt)
        n += step; seq.append(nxt); cur = nxt
    return n, T, seq


def diag(args):
    """枚数のほか, 周期 T, 箱の幅 W, 箱の上端の位置などを返す (幾何の確かめ用)."""
    path, box = args
    img = cv2.imread(str(path))
    x, y, w, h = box
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    s = TARGET_H / (y1 - y0)
    L, Cc = prep(img, box); E = edge_map(L, Cc)
    P, _ = register(strip_profiles(E, 15, 0.6), 4)
    n, T, seq = count_chain(P)
    gaps = [a - b for a, b in zip(seq, seq[1:]) if 0.65 * T <= a - b <= 1.4 * T]
    Tm = float(np.median(gaps)) if gaps else T
    return dict(n=n, T=Tm, W=w * s, top=(y - y0) * s, bottom=(y + h - y0) * s, seq=seq)


S_THR = float(os.environ.get("S_THR", "0.3"))
C_REL = float(os.environ.get("C_REL", "0.15"))


def periodicity(P, T):
    """各高さで, 縦の形が 1 周期下の形とどれだけ似ているか (局所の相関). 側面で高く, 上の面で低い."""
    T = int(round(T)); H = len(P)
    q = P - cv2.blur(P.reshape(-1, 1), (1, int(2 * T) | 1)).ravel()
    sh = np.zeros(H); sh[:H - T] = q[T:]          # sh[y] = q[y + T] (1 周期下)
    k = (1, int(3 * T) | 1)
    num = cv2.blur((q * sh).reshape(-1, 1), k).ravel()
    den = np.sqrt(cv2.blur((q * q).reshape(-1, 1), k).ravel() * cv2.blur((sh * sh).reshape(-1, 1), k).ravel()) + 1e-9
    return num / den


def count_periodic(P):
    """下から境目をたどる. 次の山は弱くてもよいが, その高さで縞の繰り返しが続いている間だけ進む."""
    H = len(P)
    lower = P[int(H * 0.55):]
    T = float(period(lower, 8, max(10, len(lower) // 2)))
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), max(1.0, T / 8)).ravel()
    pk = [i for i in range(1, H - 1) if Ps[i] > Ps[i - 1] and Ps[i] >= Ps[i + 1]]
    if not pk: return 0, T, []
    def contrast(i):
        a = max(0, int(i - 0.5 * T)); b = min(H, int(i + 0.5 * T) + 1)
        return Ps[i] - 0.5 * (Ps[a:i + 1].min() + Ps[i:b].min())
    con = {i: contrast(i) for i in pk}
    bottom = [i for i in pk if i > H * 0.5]
    if not bottom: return 0, T, []
    ref = np.percentile([con[i] for i in bottom], REF_PCT)
    start = max(i for i in bottom if con[i] >= 0.4 * ref)
    S = periodicity(Ps, T)
    seq, n, cur = [start], 0, start
    while True:
        # 強い山 (前の規則) か, 弱くても縞の繰り返しが続いている山なら進む
        ok = lambda i: con[i] >= 0.35 * ref or (con[i] >= C_REL * ref and S[int((cur + i) / 2)] >= S_THR)
        cand = [i for i in pk if cur - 1.4 * T <= i <= cur - 0.65 * T and ok(i)]
        step = 1
        if not cand:
            cand = [i for i in pk if cur - 2.4 * T <= i <= cur - 1.6 * T and ok(i)]
            step = 2
        if not cand: break
        nxt = max(cand, key=lambda i: con[i])
        if step == 1: T = 0.8 * T + 0.2 * (cur - nxt)
        n += step; seq.append(nxt); cur = nxt
        S = periodicity(Ps, T) if step == 1 else S
    return n, T, seq


L_THR = float(os.environ.get("L_THR", "0.6"))


def trace_len(En, y0, xc, direction, thr=0.25, miss=6, step=2):
    """境目を (xc, y0) から左か右へ, 1 歩ごとに上下 1 画素まで動かしてたどり, 続いた横の長さを返す."""
    H, W = En.shape
    y, x, last_ok, misses = y0, xc, xc, 0
    while 0 <= x + direction * step < W:
        x += direction * step
        lo, hi = max(0, y - 1), min(H, y + 2)
        y = lo + int(np.argmax(En[lo:hi, x]))
        if En[y, x] >= thr: last_ok, misses = x, 0
        else:
            misses += 1
            if misses > miss: break
    return abs(last_ok - xc)


def count_seam(E):
    """真ん中の山を境目の候補とし, 左右へたどって幅の L_THR 以上続いたものだけで, 下から数える."""
    H, W = E.shape
    P, _ = register(strip_profiles(E, 15, 0.6), 4)
    lower = P[int(H * 0.55):]
    T = float(period(lower, 8, max(10, len(lower) // 2)))
    Es = cv2.GaussianBlur(E, (0, 0), 1.2)
    lvl = np.percentile(Es[H // 2:, W // 4: 3 * W // 4], 90)
    En = Es / (lvl + 1e-9)
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), max(1.0, T / 8)).ravel()
    pk = [i for i in range(1, H - 1) if Ps[i] > Ps[i - 1] and Ps[i] >= Ps[i + 1]]
    xc = W // 2
    good = []
    for y0 in pk:
        # 真ん中の近くで一番強い位置から始める
        ys = max(0, y0 - 2) + int(np.argmax(En[max(0, y0 - 2):y0 + 3, xc]))
        ln = trace_len(En, ys, xc, -1) + trace_len(En, ys, xc, +1)
        if ln >= L_THR * W: good.append(y0)
    if not good: return 0, T, []
    bottom = [i for i in good if i > H * 0.5]
    if not bottom: return 0, T, []
    cur = max(bottom); seq, n = [cur], 0
    while True:
        c1 = [i for i in good if cur - 1.4 * T <= i <= cur - 0.65 * T]
        if c1: nxt, st = min(c1, key=lambda i: abs(cur - T - i)), 1
        else:
            c2 = [i for i in good if cur - 2.4 * T <= i <= cur - 1.6 * T]
            if not c2: break
            nxt, st = min(c2, key=lambda i: abs(cur - 2 * T - i)), 2
        if st == 1: T = 0.8 * T + 0.2 * (cur - nxt)
        n += st; seq.append(nxt); cur = nxt
    return n, T, seq


def foreign_profile(lab):
    """真ん中の帯の各行で, 側面の 2 色 (白とチップの色) のどちらからも遠い画素の割合.

    2 色は ROI の下側の真ん中から k-means で求める. 上の面の絵柄 (黒やホログラム) で高くなる.
    """
    H, W = lab.shape[:2]
    band = lab[:, int(W * 0.4):int(W * 0.6)].reshape(H, -1, 3)
    sample = band[int(H * 0.7):].reshape(-1, 3).astype(np.float32)
    _, _, centers = cv2.kmeans(sample, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    d = np.min(np.stack([np.linalg.norm(band - c, axis=2) for c in centers]), axis=0)
    return (d > 30).mean(axis=1)


def diag2(args):
    """縞の境目の列 (下から), 周期, 絵柄の上端と下端を返す (上の面の縁の割り出しの確かめ用)."""
    path, box = args
    img = cv2.imread(str(path))
    x, y, w, h = box
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    s = TARGET_H / (y1 - y0)
    roi = cv2.resize(img[y0:y1, x:x + w], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
    L, Cc = lab[..., 0], np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    E = edge_map(L, Cc)
    P, _ = register(strip_profiles(E, 15, 0.6), 4)
    n, T, seq = count_periodic(P)
    F = foreign_profile(lab)
    Fs = cv2.blur(F.reshape(-1, 1), (1, max(3, int(T / 2)) | 1)).ravel()
    H = len(Fs); logo = Fs > 0.3
    # 上 7 割の中で一番長い絵柄の行の続き
    best, cur, st = (0, 0, 0), 0, 0
    for i in range(int(H * 0.7)):
        if logo[i]:
            if cur == 0: st = i
            cur += 1
            if cur > best[0]: best = (cur, st, i)
        else: cur = 0
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), max(1.0, T / 8)).ravel()
    S = periodicity(Ps, T)
    s_logo = float(S[best[1]:best[2] + 1].mean()) if best[0] else 1.0
    return dict(n=n, T=float(T), seq=[int(v) for v in seq], logo_top=best[1], logo_bot=best[2], logo_len=best[0], s_logo=s_logo, top=(y - y0) * s)


def analyze(args):
    method, path, box = args
    img = cv2.imread(str(path))
    L, C = prep(img, box)
    E = edge_map(L, C)
    if method == "center":
        P = strip_profiles(E, 1, 0.12)[0]
    elif method == "seam":
        n, T, seq = count_seam(E)
        return n
    elif method == "register":
        P, _ = register(strip_profiles(E, 15, 0.6), 4)
    n, T, seq = count_periodic(P) if os.environ.get("COUNT") == "periodic" else count_chain(P)
    return n


def main():
    method = sys.argv[1]; keys = sys.argv[2:] or ["free", "yoko", "far"]
    for key in keys:
        data = load(key)
        jobs = [(method, p, b) for n, p, t, bs in data for b in bs]
        with ProcessPoolExecutor(4) as ex:
            res = iter(list(ex.map(analyze, jobs)))
        lines, ok = [], 0
        for n, p, t, bs in data:
            pred = sorted(next(res) for _ in bs)
            ok += pred == t
            lines.append(f"{n}\t{','.join(map(str, t))}\t{','.join(map(str, pred))}")
        (HERE / "results" / f"{method}{os.environ.get('TAG', '')}_{key}.tsv").write_text("name\ttruth\tpred\n" + "\n".join(lines) + "\n")
        print(f"{method} {key}: {ok}/{len(data)} = {ok / len(data):.1%}")


if __name__ == "__main__":
    main()
