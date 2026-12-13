"""白い縞の切り出しを目で確かめる. 使い方: python look.py <出力画像> <名前の一部>..."""
import sys, cv2, numpy as np
from common import load

def white_mask(roi):
    """白い縞: 横に細長い窓の平均 (隣の色の縞を含む) より明るく, 色が薄い画素."""
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]; C = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    k = (max(3, roi.shape[1] // 5) | 1, 3)
    Lm = cv2.blur(L, k); Cm = cv2.blur(C, k)
    score = (L - Lm) + 1.5 * (Cm - C)
    return ((score > 10) & (C < 35)).astype(np.uint8) * 255

items = {n: (p, b) for k in ("free", "yoko") for n, p, t, b in load(k)}
tiles = []
for key in sys.argv[2:]:
    n = next(x for x in items if key in x); p, boxes = items[n]
    img = cv2.imread(str(p)); x, y, w, h = boxes[0]
    roi = img[y:y + h, x:x + w]; s = 450 / max(roi.shape[:2]); roi = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = white_mask(roi)
    t = np.zeros((450, 900, 3), np.uint8); t[:roi.shape[0], :roi.shape[1]] = roi; t[:m.shape[0], 450:450 + m.shape[1]] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    cv2.putText(t, n[-9:], (5, 20), 0, 0.6, (0, 0, 255), 2); tiles.append(t)
cv2.imwrite(sys.argv[1], np.vstack(tiles))
