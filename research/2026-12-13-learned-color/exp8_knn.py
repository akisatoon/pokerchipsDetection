"""実験 9: kNN を, 学習データとテストデータに分けて測る (2026-12-13 の追加の依頼).

分け方 (どれも写真単位. 同じ写真は学習とテストの両方に入らない):
  A 同じ環境の中 : 環境ごとに, 写真をランダムに 学習 50% / テスト 50% に分ける. v2_single は色ごとに半分ずつ (層別)
  B 全環境まとめ : 3 つの環境の写真をまとめ, 環境ごとに半分ずつ学習へ (層別) . テストは残り
  C 環境をまたぐ : 2 つの環境の写真すべてで学習し, 残り 1 つの環境でテストする (学習していない現場を模す)
A と B は分け方を R 回変えて平均と標準偏差を出す. C は分け方が 1 通り.

比べるもの:
  fixed     : 今の判定の考え方 (固定の基準色). 基準色は v1_multi から作られたので, v1_multi のテストでは有利
  中心      : 学習データの色ごとの平均に最も近い色 (固定の基準色を学習データで作り直したものに当たる)
  kNN       : 学習データのチップのうち近い k 個の多数決. k = 1, 3, 5, 9. 距離で重みを付ける版 (w) も
特徴: wb (白で割る補正. 今の core と同じ) と raw (補正なし). L の重みは 0.5.

    ../../.venv/bin/python exp8_knn.py > out/exp8.txt
"""

import os

import numpy as np

from lib import COLORS, K, Fixed, KNN, NearestCentroid, load, scale, scores

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(os.environ.get("R", 50))
ENVS = ["v2_single", "v2_far", "v1_multi"]
W_L = 0.5


class KNNWeighted:
    """距離の逆数で重みを付ける kNN."""

    def __init__(self, k=5, w_l=W_L):
        self.k, self.w_l = k, w_l

    def fit(self, X, y):
        self.X, self.y = scale(X, self.w_l), np.asarray(y)
        return self

    def predict(self, X):
        d = np.sqrt(((scale(X, self.w_l)[:, None] - self.X[None]) ** 2).sum(-1))
        nn = np.argsort(d, 1)[:, :self.k]
        votes = np.zeros((len(X), K))
        for j in range(nn.shape[1]):
            np.add.at(votes, (np.arange(len(X)), self.y[nn[:, j]]), 1.0 / (d[np.arange(len(X)), nn[:, j]] + 1e-3))
        return votes.argmax(1)


METHODS = {
    "fixed(今の判定)": ("wb", lambda: Fixed(W_L)),
    "中心/wb": ("wb", lambda: NearestCentroid(W_L, fallback="refs")),
    "kNN k=1/wb": ("wb", lambda: KNN(1, W_L)),
    "kNN k=3/wb": ("wb", lambda: KNN(3, W_L)),
    "kNN k=5/wb": ("wb", lambda: KNN(5, W_L)),
    "kNN k=9/wb": ("wb", lambda: KNN(9, W_L)),
    "kNN k=5 w/wb": ("wb", lambda: KNNWeighted(5)),
    "中心/raw": ("raw", lambda: NearestCentroid(W_L, fallback="refs")),
    "kNN k=1/raw": ("raw", lambda: KNN(1, W_L)),
    "kNN k=5/raw": ("raw", lambda: KNN(5, W_L)),
    "kNN k=5 w/raw": ("raw", lambda: KNNWeighted(5)),
}


def half_split(data, env_idx, rng):
    """環境の写真を半分ずつに分ける. v2_single は色ごとに半分ずつ."""
    m = (data["env"] == env_idx) & (data["label"] >= 0)
    imgs = np.unique(data["img"][m])
    if data["envs"][env_idx] == "v2_single":
        train = []
        for c in range(K):
            cand = [i for i in imgs if data["label"][m & (data["img"] == i)][0] == c]
            train += list(rng.choice(cand, len(cand) // 2, replace=False))
    else:
        train = list(rng.choice(imgs, len(imgs) // 2, replace=False))
    return np.array(train), np.array([i for i in imgs if i not in set(train)])


def evaluate(data, train_imgs, test_imgs):
    mtr = np.isin(data["img"], train_imgs) & (data["label"] >= 0)
    mte = np.isin(data["img"], test_imgs) & (data["label"] >= 0)
    out = {}
    for name, (feat, mk) in METHODS.items():
        clf = mk().fit(data[feat][mtr], data["label"][mtr])
        pred = clf.predict(data[feat][mte])
        out[name] = scores(data, mte, pred)[:2] + (pred, data["label"][mte])
    return out


def table(title, res, cols):
    print(f"\n## {title}")
    print("チップの正答率 平均±標準偏差 [スタックの色がすべて合う割合]")
    print(f"{'やり方':<16}" + "".join(f"{c:>26}" for c in cols))
    for name in METHODS:
        line = f"{name:<16}"
        for c in cols:
            a = np.array([(x[0], x[1]) for x in res[c][name]])
            sd = f"±{a[:, 0].std():.3f}" if len(a) > 1 else "      "
            line += f"{a[:, 0].mean():>14.3f}{sd} [{a[:, 1].mean():.2f}]"
        print(line, flush=True)


def confusion(title, res, col, name):
    y = np.concatenate([x[3] for x in res[col][name]])
    p = np.concatenate([x[2] for x in res[col][name]])
    cm = np.zeros((K, K), int)
    np.add.at(cm, (y, p), 1)
    print(f"\n### 取り違え ({title}, {name}). 行が正解, 列が判定. 全試行の合計")
    print(" " * 8 + "".join(f"{c[:6]:>7}" for c in COLORS))
    for i in range(K):
        if cm[i].sum():
            print(f"{COLORS[i]:<8}" + "".join(f"{v:>7}" for v in cm[i]))


def main():
    data = load(os.path.join(HERE, "chips.npz"))
    envs = list(data["envs"])
    ids = {e: envs.index(e) for e in ENVS}

    # A: 同じ環境の中
    resA = {e: {} for e in ENVS}
    for rep in range(R):
        rng = np.random.default_rng(rep)
        for e in ENVS:
            tr, te = half_split(data, ids[e], rng)
            for name, v in evaluate(data, tr, te).items():
                resA[e].setdefault(name, []).append(v)
    table(f"A 同じ環境の中で 学習 50% / テスト 50% (R={R})", resA, ENVS)

    # B: 全環境まとめ
    resB = {"全環境": {}}
    for rep in range(R):
        rng = np.random.default_rng(1000 + rep)
        tr, te = [], []
        for e in ENVS:
            a, b = half_split(data, ids[e], rng)
            tr += list(a)
            te += list(b)
        for name, v in evaluate(data, np.array(tr), np.array(te)).items():
            resB["全環境"].setdefault(name, []).append(v)
    table(f"B 全環境をまとめて 学習 50% / テスト 50% (R={R})", resB, ["全環境"])

    # C: 環境をまたぐ
    resC = {}
    for test_env in ENVS:
        tr = np.unique(data["img"][np.isin(data["env"], [ids[e] for e in ENVS if e != test_env]) & (data["label"] >= 0)])
        te = np.unique(data["img"][(data["env"] == ids[test_env]) & (data["label"] >= 0)])
        col = f"テスト={test_env}"
        resC[col] = {name: [v] for name, v in evaluate(data, tr, te).items()}
    table("C 環境をまたぐ (2 つの環境で学習し, 残り 1 つでテスト)", resC, list(resC))

    confusion("C テスト=v2_single", resC, "テスト=v2_single", "kNN k=5/wb")
    confusion("C テスト=v1_multi", resC, "テスト=v1_multi", "kNN k=5/wb")
    confusion("A v2_single", resA, "v2_single", "kNN k=5/wb")


if __name__ == "__main__":
    main()
