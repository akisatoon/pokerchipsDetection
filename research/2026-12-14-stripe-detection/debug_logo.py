"""絵柄の割合 (foreign) を描く."""
import sys, cv2, numpy as np
import count as C
from common import load
items = {n: (p, t, b) for k in ("free",) for n, p, t, b in load(k)}
tiles = []
for key in sys.argv[2:]:
    n = next(x for x in items if key in x); p, t, bs = items[n]
    img = cv2.imread(str(p)); x, y, w, h = bs[0]
    y0 = max(0, int(y - 0.06 * h)); y1 = min(img.shape[0], int(y + h + 0.08 * h))
    s = C.TARGET_H / (y1 - y0); roi = cv2.resize(img[y0:y1, x:x + w], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    F = C.foreign_profile(cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32))
    g = np.full((len(F), 150, 3), 255, np.uint8)
    for i in range(1, len(F)): cv2.line(g, (int(F[i - 1] * 140), i - 1), (int(F[i] * 140), i), (255, 0, 0), 2)
    cv2.line(g, (42, 0), (42, len(F)), (0, 0, 255), 1)
    tl = np.hstack([roi, g]); sc = 500 / tl.shape[0]; tl = cv2.resize(tl, None, fx=sc, fy=sc)
    cv2.putText(tl, n[-9:], (5, 20), 0, 0.6, (0, 0, 255), 2); tiles.append(tl)
cv2.imwrite(sys.argv[1], np.hstack(tiles))
