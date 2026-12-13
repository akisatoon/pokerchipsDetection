"""境目をたどった線を描く. 幅の L_THR 以上続いた線を緑, 短い線を赤にする."""
import sys, cv2, numpy as np
import count as C
from common import load
items = {n: (p, t, b) for k in ("free",) for n, p, t, b in load(k)}
tiles = []
for key in sys.argv[2:]:
    n = next(x for x in items if key in x); p, t, bs = items[n]
    img = cv2.imread(str(p)); L, Cc = C.prep(img, bs[0]); E = C.edge_map(L, Cc)
    x, y, w, h = bs[0]; y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    vis = cv2.resize(img[y0:y1, x:x + w], (L.shape[1], L.shape[0]))
    H, W = E.shape
    P, _ = C.register(C.strip_profiles(E, 15, 0.6), 4)
    Es = cv2.GaussianBlur(E, (0, 0), 1.2); En = Es / (np.percentile(Es[H // 2:, W // 4:3 * W // 4], 90) + 1e-9)
    Ps = cv2.GaussianBlur(P.reshape(-1, 1), (0, 0), 2).ravel()
    pk = [i for i in range(1, H - 1) if Ps[i] > Ps[i - 1] and Ps[i] >= Ps[i + 1]]
    for y0_ in pk:
        ys = max(0, y0_ - 2) + int(np.argmax(En[max(0, y0_ - 2):y0_ + 3, W // 2]))
        for d in (-1, 1):
            yy, xx, pts, miss = ys, W // 2, [], 0
            while 0 <= xx + 2 * d < W:
                xx += 2 * d; lo, hi = max(0, yy - 1), min(H, yy + 2); yy = lo + int(np.argmax(En[lo:hi, xx]))
                if En[yy, xx] >= 0.25: miss = 0
                else:
                    miss += 1
                    if miss > 6: break
                pts.append((xx, yy))
            ln = C.trace_len(En, ys, W // 2, -1) + C.trace_len(En, ys, W // 2, 1)
            col = (0, 255, 0) if ln >= 0.6 * W else (0, 0, 255)
            for a, b in zip(pts, pts[1:]): cv2.line(vis, a, b, col, 1)
    s = 700 / vis.shape[0]; vis = cv2.resize(vis, None, fx=s, fy=s)
    cv2.putText(vis, f"{n[-9:]} t={t}", (5, 22), 0, 0.7, (0, 0, 255), 2); tiles.append(vis)
cv2.imwrite(sys.argv[1], np.hstack([cv2.copyMakeBorder(t, 0, 700 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]))
