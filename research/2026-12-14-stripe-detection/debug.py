"""数え方の途中を絵にする. 使い方: python debug.py <方法> <出力画像> <名前の一部>..."""
import sys, cv2, numpy as np
import count as C
from common import load

method, out = sys.argv[1], sys.argv[2]
items = {n: (p, t, b) for k in ("free", "yoko", "far") for n, p, t, b in load(k)}
tiles = []
for key in sys.argv[3:]:
    n = next(x for x in items if key in x); p, t, boxes = items[n]
    img = cv2.imread(str(p)); x, y, w, h = boxes[0]
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    L, Cc = C.prep(img, boxes[0]); E = C.edge_map(L, Cc)
    if method == "center": P = C.strip_profiles(E, 1, 0.12)[0]
    else: P, _ = C.register(C.strip_profiles(E, 15, 0.6), 4)
    cnt, T, seq = C.count_chain(P)
    roi = cv2.resize(img[y0:y1, x:x + w], (L.shape[1], L.shape[0]))
    for yy in seq: cv2.line(roi, (0, yy), (roi.shape[1], yy), (0, 165, 255), 2)
    g = np.full((roi.shape[0], 250, 3), 255, np.uint8)
    pn = (P / P.max() * 240).astype(int)
    for i in range(1, len(P)): cv2.line(g, (pn[i - 1], i - 1), (pn[i], i), (0, 0, 0), 1)
    t_ = np.hstack([roi, g]); s = 600 / t_.shape[0]; t_ = cv2.resize(t_, None, fx=s, fy=s)
    cv2.putText(t_, f"{n[-9:]} t={t} p={cnt} T={T}", (5, 22), 0, 0.7, (0, 0, 255), 2)
    tiles.append(t_)
W = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
rows = [np.hstack(tiles[i:i + 3]) if len(tiles[i:i + 3]) == 3 else np.hstack(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3]))) for i in range(0, len(tiles), 3)]
cv2.imwrite(out, np.vstack(rows))
