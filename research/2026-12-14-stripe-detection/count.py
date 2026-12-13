"""縞の境目から枚数を数える試作.

使い方: python count.py <方法> [データセット...]   (方法: center, register)
結果は results/<方法>_<データセット>.tsv に書き, 正答率を出す.
"""
import sys, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import load, HERE

TARGET_H = 800  # ROI をこの高さにそろえる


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
    ref = np.percentile([con[i] for i in bottom], 80)
    start = max(i for i in bottom if con[i] >= 0.4 * ref)
    seq, n, gaps = [start], 0, []
    cur = start
    while True:
        acc = np.median([con[i] for i in seq])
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


def analyze(args):
    method, path, box = args
    img = cv2.imread(str(path))
    L, C = prep(img, box)
    E = edge_map(L, C)
    if method == "center":
        P = strip_profiles(E, 1, 0.12)[0]
    elif method == "register":
        P, _ = register(strip_profiles(E, 15, 0.6), 4)
    n, T, seq = count_chain(P)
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
        (HERE / "results" / f"{method}_{key}.tsv").write_text("name\ttruth\tpred\n" + "\n".join(lines) + "\n")
        print(f"{method} {key}: {ok}/{len(data)} = {ok / len(data):.1%}")


if __name__ == "__main__":
    main()
