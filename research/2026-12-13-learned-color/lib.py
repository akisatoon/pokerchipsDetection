"""分類のやり方と評価の道具.

どの分類器も fit(X, y) で合わせる用のチップ (特徴と色) を受け取り, predict(X) で色の番号を返す.
特徴は Lab (3 次元). L の重み w_l を掛けてから距離を測る (明るさは影で揺れやすいため).
"""

import itertools

import numpy as np

COLORS = ["red", "blue", "yellow", "black", "gray", "purple", "green"]
K = len(COLORS)
# core/src/color.cpp の kReferences (wb の特徴). 今の固定の基準色.
REFS = np.array([
    [35.5, 35.6, 22.3], [18.3, 12.4, -27.9], [70.0, 1.9, 53.0], [9.3, 0.2, -2.0],
    [49.4, -2.3, -0.9], [37.3, 27.5, -7.2], [37.8, -19.9, 4.8],
])


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def scale(X, w_l):
    X = np.asarray(X, float).copy()
    X[..., 0] *= w_l
    return X


def fill_missing(mu, X, y, how):
    """合わせる側にない色の中心を補う. how='refs' は固定の基準色, 'affine' は写っている色から求めた
    環境の 1 次変換の逆で基準色を今の照明に写したもの (写っている色が 3 色以上のとき)."""
    miss = np.isnan(mu[:, 0])
    if not miss.any():
        return mu
    if how == "affine" and len(np.unique(y)) >= 3:
        M = AffineToRefs().fit(X, y).M
        try:
            mu[miss] = (REFS[miss] - M[3]) @ np.linalg.inv(M[:3])
            return mu
        except np.linalg.LinAlgError:
            pass
    mu[miss] = REFS[miss]
    return mu


# ---- 分類器 -----------------------------------------------------------------

class Fixed:
    """今の判定の考え方: 固定の基準色に最も近い色 (チップの中央値で判定)."""

    def __init__(self, w_l=0.5, refs=REFS):
        self.w_l, self.refs = w_l, refs

    def fit(self, X, y):
        return self

    def predict(self, X):
        d = ((scale(X, self.w_l)[:, None] - scale(self.refs, self.w_l)[None]) ** 2).sum(-1)
        return d.argmin(1)


class NearestCentroid:
    """色ごとの平均 (中心) に最も近い色. 合わせる側にない色は fallback (固定の基準色) を使う."""

    def __init__(self, w_l=0.5, fallback="refs"):
        self.w_l, self.fallback = w_l, fallback

    def fit(self, X, y):
        self.cent = np.full((K, 3), np.nan)
        for c in range(K):
            if (y == c).any():
                self.cent[c] = X[y == c].mean(0)
        if self.fallback:
            self.cent = fill_missing(self.cent, X, y, self.fallback)
        return self

    def predict(self, X):
        C = scale(self.cent, self.w_l)
        d = ((scale(X, self.w_l)[:, None] - C[None]) ** 2).sum(-1)
        d[:, np.isnan(C[:, 0])] = np.inf
        return d.argmin(1)

    def margin(self, X):
        """1 位と 2 位の距離の比 (小さいほど自信がある)."""
        C = scale(self.cent, self.w_l)
        d = np.sqrt(((scale(X, self.w_l)[:, None] - C[None]) ** 2).sum(-1))
        d[:, np.isnan(C[:, 0])] = np.inf
        s = np.sort(d, 1)
        return s[:, 0] / np.maximum(s[:, 1], 1e-9)


class KNN:
    def __init__(self, k=3, w_l=0.5):
        self.k, self.w_l = k, w_l

    def fit(self, X, y):
        self.X, self.y = scale(X, self.w_l), np.asarray(y)
        return self

    def predict(self, X):
        d = ((scale(X, self.w_l)[:, None] - self.X[None]) ** 2).sum(-1)
        k = min(self.k, len(self.y))
        nn = np.argsort(d, 1)[:, :k]
        votes = np.zeros((len(X), K))
        for j in range(k):
            np.add.at(votes, (np.arange(len(X)), self.y[nn[:, j]]), 1.0 - 0.01 * j)
        return votes.argmax(1)


class Gaussian:
    """色ごとの正規分布 (平均と共分散). 共分散は全体で共有したもの (pooled) に shrink だけ寄せる.

    shrink=1 で LDA (共分散を共有), 0 で QDA. 少ないデータでも尖らないよう対角に reg を足す.
    """

    def __init__(self, shrink=0.5, reg=4.0, fallback="refs"):
        self.shrink, self.reg, self.fallback = shrink, reg, fallback

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu = np.full((K, 3), np.nan)
        res = []
        covs = {}
        for c in range(K):
            m = y == c
            if m.any():
                self.mu[c] = X[m].mean(0)
                res.append(X[m] - self.mu[c])
                if m.sum() > 3:
                    covs[c] = np.cov(X[m].T)
        R = np.concatenate(res)
        pooled = R.T @ R / max(len(R) - 1, 1) + self.reg * np.eye(3)
        self.mu = fill_missing(self.mu, X, y, self.fallback)
        self.icov, self.logdet = [], []
        for c in range(K):
            S = pooled if c not in covs else (1 - self.shrink) * (covs[c] + self.reg * np.eye(3)) + self.shrink * pooled
            self.icov.append(np.linalg.inv(S))
            self.logdet.append(np.linalg.slogdet(S)[1])
        return self

    def loglik(self, X):
        X = np.asarray(X, float)
        out = np.empty((len(X), K))
        for c in range(K):
            D = X - self.mu[c]
            out[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", D, self.icov[c], D) + self.logdet[c])
        return out

    def predict(self, X):
        return self.loglik(X).argmax(1)


class AffineToRefs:
    """環境の色ずれを Lab の 1 次変換 (3x3 + ずれ) で表し, 合わせる用のチップから最小二乗で求める.

    変換したあとは固定の基準色で判定する. 合わせる側にない色も判定できる.
    """

    def __init__(self, w_l=0.5, ridge=1.0):
        self.w_l, self.ridge = w_l, ridge

    def fit(self, X, y):
        A = np.c_[X, np.ones(len(X))]
        T = REFS[y]
        # 単位変換に寄せる ridge (少ないデータで暴れないように)
        I = np.r_[np.eye(3), np.zeros((1, 3))]
        lam = self.ridge * np.diag([1, 1, 1, 0.0])
        self.M = np.linalg.solve(A.T @ A + lam, A.T @ T + lam @ I)
        return self

    def predict(self, X):
        Z = np.c_[X, np.ones(len(X))] @ self.M
        return Fixed(self.w_l).predict(Z)


# ---- ラベルなし: k-means --------------------------------------------------------

def kmeans(X, k, rng, n_init=10, iters=50):
    best, best_in = None, np.inf
    for _ in range(n_init):
        # k-means++ の初期値
        c = [X[rng.integers(len(X))]]
        for _ in range(k - 1):
            d = np.min(((X[:, None] - np.array(c)[None]) ** 2).sum(-1), 1)
            c.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        c = np.array(c)
        for _ in range(iters):
            a = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            nc = np.array([X[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
            if np.allclose(nc, c):
                break
            c = nc
        inertia = ((X - c[a]) ** 2).sum()
        if inertia < best_in:
            best, best_in = (c, a), inertia
    return best[0], best[1], best_in


def hungarian_small(cost):
    """行 (グループ) を列 (色) に 1 対 1 で割り当てる. 行は 7 以下なので全探索."""
    n, m = cost.shape
    best, best_p = np.inf, None
    for p in itertools.permutations(range(m), n):
        s = cost[np.arange(n), p].sum()
        if s < best:
            best, best_p = s, p
    return np.array(best_p)


class KMeansNamed:
    """合わせる用のチップを正解なしで k 個のグループに分け, グループに色名を付ける.

    naming:
      'user'  : グループの中で一番多い本当の色を名前にする (ユーザーがグループごとに 1 回名前を付けるのを模す)
      'auto'  : グループの中心を固定の基準色に 1 対 1 で割り当てる (人の手がいらない)
      'affine': 'auto' で付けた名前から環境の 1 次変換を求め, 変換してから名前を付け直す (2 回まわす)
    k: グループの数. None なら合わせる側に写っている色の数 (正解から数える. 人が「何色あるか」を教える想定).
    """

    def __init__(self, naming="user", k=None, w_l=0.5, seed=0):
        self.naming, self.k, self.w_l = naming, k, w_l
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        k = self.k or len(np.unique(y))
        k = min(k, len(X))
        Xs = scale(X, self.w_l)
        cent, assign, _ = kmeans(Xs, k, self.rng)
        cent = cent.copy()
        cent[:, 0] /= self.w_l
        if self.naming == "user":
            names = np.array([np.bincount(y[assign == j], minlength=K).argmax() if (assign == j).any() else 0
                              for j in range(k)])
        else:
            cost = ((scale(cent, self.w_l)[:, None] - scale(REFS, self.w_l)[None]) ** 2).sum(-1)
            names = hungarian_small(cost)
            if self.naming == "affine":
                aff = AffineToRefs(self.w_l).fit(cent, names)
                Z = np.c_[cent, np.ones(k)] @ aff.M
                cost = ((scale(Z, self.w_l)[:, None] - scale(REFS, self.w_l)[None]) ** 2).sum(-1)
                names = hungarian_small(cost)
        self.cent, self.names = cent, names
        return self

    def predict(self, X):
        d = ((scale(X, self.w_l)[:, None] - scale(self.cent, self.w_l)[None]) ** 2).sum(-1)
        return self.names[d.argmin(1)]


# ---- 評価の道具 -----------------------------------------------------------------

def split_images(data, env_idx, n_calib, rng, stratify_single=False):
    """写真 (img) 単位でランダムに分ける. 合わせる側の img の集合と, テスト側の img の集合を返す.

    stratify_single: 単色のセット用. 写真の色ごとに n_calib 枚ずつ選ぶ (全色が合わせる側に入るように).
    """
    m = (data["env"] == env_idx) & (data["label"] >= 0)
    imgs = np.unique(data["img"][m])
    if stratify_single:
        color_of = {i: data["label"][m & (data["img"] == i)][0] for i in imgs}
        calib = []
        for c in range(K):
            cand = [i for i in imgs if color_of[i] == c]
            if cand:
                calib += list(rng.choice(cand, min(n_calib, len(cand) - 1), replace=False))
    else:
        calib = list(rng.choice(imgs, n_calib, replace=False))
    test = [i for i in imgs if i not in set(calib)]
    return np.array(calib), np.array(test)


def scores(data, mask, pred):
    """チップの正答率と, スタックの色がすべて合う割合."""
    y = data["label"][mask]
    ok = pred == y
    st = data["stack"][mask]
    stack_ok = [ok[st == s].all() for s in np.unique(st)]
    return ok.mean(), float(np.mean(stack_ok)), len(y)
