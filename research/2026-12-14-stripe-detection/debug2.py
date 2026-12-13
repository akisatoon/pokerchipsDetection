"""プロファイルと, 帯の揃い (coherence) を並べて描く."""
import sys, cv2, numpy as np
import count as C
from common import load
out = sys.argv[1]
items = {n: (p, t, b) for k in ("free", "yoko", "far") for n, p, t, b in load(k)}
tiles = []
for key in sys.argv[2:]:
    n = next(x for x in items if key in x); p, t, boxes = items[n]
    img = cv2.imread(str(p)); x, y, w, h = boxes[0]
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    L, Cc = C.prep(img, boxes[0]); E = C.edge_map(L, Cc)
    profs = C.strip_profiles(E, 15, 0.6); P, sh = C.register(profs, 4)
    H = len(P); T = C.period(P[int(H * 0.55):], 8, int(H * 0.45) // 2)
    coh = C.coherence(profs, sh, T)
    roi = cv2.resize(img[y0:y1, x:x + w], (L.shape[1], L.shape[0]))
    g = np.full((H, 300, 3), 255, np.uint8)
    pn = (P / P.max() * 140).astype(int); cn = (150 + np.clip(coh, 0, 1) * 140).astype(int)
    cv2.line(g, (150 + 70, 0), (150 + 70, H), (200, 200, 200), 1)
    for i in range(1, H):
        cv2.line(g, (pn[i - 1], i - 1), (pn[i], i), (0, 0, 0), 1); cv2.line(g, (cn[i - 1], i - 1), (cn[i], i), (255, 0, 0), 2)
    t_ = np.hstack([roi, g]); s = 500 / t_.shape[0]; t_ = cv2.resize(t_, None, fx=s, fy=s)
    cv2.putText(t_, f"{n[-9:]} t={t} T={T}", (5, 22), 0, 0.7, (0, 0, 255), 2); tiles.append(t_)
W = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
