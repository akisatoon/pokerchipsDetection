"""stacks.json から, チップ 1 枚ごとの特徴と正解を chips.npz にまとめる.

画素の選び方は core/src/color.cpp と同じ (左右 15% と上下 20% を削り, 白い縞を除く).
特徴は正規化の仕方を変えた 3 種類の Lab の中央値と, 画素の標本.
  raw    : 補正なし
  bright : 明るさだけスタックの白で合わせる (色合いは補正しない)
  wb     : スタックの白で RGB ごとに割る (今の core と同じ補正)

正解のあるスタックは, 検出したスタックと枚数が同じものだけを使う (色とチップの対応が取れるのはそのときだけ).
正解のないデータ (v1_single_nolabel) は label を -1 にする.

    .venv/bin/python research/2026-12-13-learned-color/chips.py
"""

import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["red", "blue", "yellow", "black", "gray", "purple", "green"]
SIDE, SEAM = 0.15, 0.2
N_PIX = 64  # チップごとに残す画素の標本の数


def estimate_white(bgr):
    """color.cpp の estimateWhite の写し."""
    px = bgr.reshape(-1, 3).astype(np.int32)
    mx, mn = px.max(1), px.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    ok = (mx < 250) & (sat < 0.35)
    if not ok.any():
        return np.array([255.0, 255.0, 255.0])
    cand, cmx = px[ok], mx[ok]
    srt = np.sort(cmx)
    thr = srt[int((len(srt) - 1) * 0.9)]
    sel = cand[cmx >= thr]
    return np.median(sel, axis=0).astype(np.float64)


def _lin(x):
    return np.power(x, 2.2)


def _srgb(x):
    return np.power(np.clip(x, 0, 1), 1 / 2.2)


def transform(roi, name):
    """ROI に人工の照明の変化をかける (BGR, uint8 -> uint8). 掛け算は線形の光の空間で行う."""
    if name == "none":
        return roi
    x = _lin(roi.astype(np.float64) / 255.0)
    h = x.shape[0]
    ramp = np.linspace(0, 1, h)[:, None, None]
    if name == "warm":      # 電球色 (B を弱く, R を強く)
        x = x * np.array([0.45, 0.75, 1.0])
    elif name == "cool":    # 日陰, 青っぽい
        x = x * np.array([1.0, 0.85, 0.6])
    elif name == "green":   # 蛍光灯の緑かぶり
        x = x * np.array([0.8, 1.0, 0.7])
    elif name == "dim":     # 暗い
        x = x * 0.25
    elif name == "bright":  # 明るすぎて白が飛ぶ
        x = x * 2.5
    elif name == "grad":    # 上から下へ暗くなる (明るさのむら)
        x = x * (1.0 - 0.75 * ramp)
    elif name == "mixed":   # 上は電球色, 下は青っぽい光 (色のむら). 白で全体を割っても消えない
        warm = np.array([0.45, 0.75, 1.0])
        cool = np.array([1.0, 0.85, 0.6])
        x = x * ((1 - ramp) * warm + ramp * cool)
    elif name == "flat":    # 彩度とコントラストの低いカメラ処理 (非線形)
        y = _srgb(x)
        g = y.mean(-1, keepdims=True)
        y = g + 0.55 * (y - g)
        y = 0.5 + 0.7 * (y - 0.5)
        return np.clip(y * 255, 0, 255).astype(np.uint8)
    else:
        raise ValueError(name)
    return np.clip(_srgb(x) * 255, 0, 255).astype(np.uint8)


def to_lab(bgr01):
    """0-1 の float BGR (N, 3) -> Lab (N, 3)."""
    a = np.clip(bgr01, 0, 1).astype(np.float32).reshape(-1, 1, 3)
    return cv2.cvtColor(a, cv2.COLOR_BGR2Lab).reshape(-1, 3)


def match_stacks(answers, detected):
    """正解のスタックと検出したスタックを枚数で対応づける. [(ans_idx, det_idx)]."""
    pairs, used = [], set()
    for ai, ans in enumerate(answers):
        cands = [di for di, d in enumerate(detected) if d["count"] == len(ans) and di not in used]
        if cands:
            # 同じ枚数の検出が複数あるとき (奥のスタックなど) は, 今の判定の色が多く合うものを選ぶ.
            # 正解は 1 スタックでも, 同じ枚数のスタックが 2 つ写っている画像がある (v2_far).
            agree = lambda d: sum(x == y for x, y in zip(detected[d]["colors"], ans))
            di = max(cands, key=agree)
            # 枚数が同じでも別のスタックのことがある (正しいスタックの枚数を誤り, 別のスタックがたまたま同じ枚数).
            # 今の判定と色が半分も合わなければ, 別のスタックとみなして使わない.
            if agree(di) >= len(ans) / 2:
                pairs.append((ai, di))
                used.add(di)
    return pairs


def main(tname="none"):
    rng = np.random.default_rng(0)
    recs = json.load(open(os.path.join(HERE, "stacks.json")))
    rows = []  # 1 チップ 1 行
    pix_raw, pix_wb = [], []
    stats = {}
    for img_id, r in enumerate(recs):
        det = r["detected"] or []
        if r["answers"] is None:
            use = [(None, di) for di in range(len(det))]
        else:
            use = match_stacks(r["answers"], det)
        st = stats.setdefault(r["env"], [0, 0])
        st[0] += len(r["answers"] or det)
        st[1] += len(use)
        if not use:
            continue
        img = cv2.imread(r["path"])
        for ai, di in use:
            d = det[di]
            x, y, w, h = d["box"]
            roi = transform(img[y:y + h, x:x + w], tname)
            left, right = int(w * SIDE), int(w * (1 - SIDE))
            center = roi[:, left:right]
            white = estimate_white(center)
            gray_white = white.mean()
            peaks = d["peaks"]
            labels = r["answers"][ai] if ai is not None else [None] * d["count"]
            for ci in range(len(peaks) - 1):
                top, bot = peaks[ci], peaks[ci + 1]
                m = int((bot - top) * SEAM)
                if bot - top - 2 * m <= 0:
                    m = 0
                seg = center[top + m:bot - m].reshape(-1, 3).astype(np.float64)
                lab_wb = to_lab(seg / np.maximum(white, 1))
                stripe = (lab_wb[:, 0] > 75) & (np.hypot(lab_wb[:, 1], lab_wb[:, 2]) < 20)
                keep = ~stripe if (~stripe).sum() > len(seg) * 0.05 else np.ones(len(seg), bool)
                sel = seg[keep]
                lab_raw = to_lab(sel / 255.0)
                lab_br = to_lab(sel / max(gray_white, 1))
                lab_w = lab_wb[keep]
                idx = rng.choice(len(sel), N_PIX, replace=len(sel) < N_PIX)
                pix_raw.append(lab_raw[idx])
                pix_wb.append(lab_w[idx])
                lab = labels[ci]
                rows.append(dict(
                    env=r["env"], img=img_id, stack=f"{img_id}_{di}", chip=ci,
                    label=COLORS.index(lab) if lab else -1,
                    base=COLORS.index(d["colors"][ci]) if d["colors"][ci] in COLORS else -1,
                    raw=np.median(lab_raw, 0), bright=np.median(lab_br, 0), wb=np.median(lab_w, 0),
                    raw_q=np.percentile(lab_raw, [25, 75], axis=0).ravel(),
                    white=white,
                ))
    for env, (n, m) in stats.items():
        print(f"{env}: 正解(または検出)のスタック {n}, 使えるスタック {m}", file=sys.stderr)
    envs = sorted({r["env"] for r in rows})
    np.savez_compressed(
        os.path.join(HERE, "chips.npz" if tname == "none" else f"chips_{tname}.npz"),
        envs=np.array(envs),
        env=np.array([envs.index(r["env"]) for r in rows]),
        img=np.array([r["img"] for r in rows]),
        stack=np.array([r["stack"] for r in rows]),
        chip=np.array([r["chip"] for r in rows]),
        label=np.array([r["label"] for r in rows]),
        base=np.array([r["base"] for r in rows]),
        raw=np.array([r["raw"] for r in rows]),
        bright=np.array([r["bright"] for r in rows]),
        wb=np.array([r["wb"] for r in rows]),
        raw_q=np.array([r["raw_q"] for r in rows]),
        white=np.array([r["white"] for r in rows]),
        pix_raw=np.array(pix_raw, dtype=np.float32),
        pix_wb=np.array(pix_wb, dtype=np.float32),
        paths=np.array([r["path"] for r in recs]),
    )
    lab = np.array([r["label"] for r in rows])
    env = np.array([r["env"] for r in rows])
    for e in envs:
        m = env == e
        print(e, "チップ", m.sum(), "色ごと", np.bincount(lab[m & (lab >= 0)], minlength=7), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "none")
