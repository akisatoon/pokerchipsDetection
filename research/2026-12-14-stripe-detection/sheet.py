"""YOLO の箱で切り出した一覧を作る (角度を目で分ける用). 使い方: python sheet.py <出力> <開始> <終了>"""
import sys, cv2, numpy as np
from common import load
data = load("free")[int(sys.argv[2]):int(sys.argv[3])]
tiles = []
for i, (n, p, t, bs) in enumerate(data, int(sys.argv[2])):
    img = cv2.imread(str(p))
    if bs:
        x, y, w, h = bs[0]; m = int(0.15 * max(w, h))
        img = img[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    tl = cv2.resize(img, (200, 200)); cv2.putText(tl, str(i), (4, 24), 0, 0.8, (0, 0, 255), 2); tiles.append(tl)
while len(tiles) % 10: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
