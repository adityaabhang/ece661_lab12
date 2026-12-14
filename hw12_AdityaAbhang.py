#!/usr/bin/env python

##  hw12_skeleton.py

__version__   = '1.0.0'
__author__    = "Aditya Abhang (aabhang@purdue.edu)"
__date__      = '2026-December-04'


__doc__ = '''
    hw12_skeleton.py

    This is the skeleton for Homework 12 of ECE 661, Computer Vision, Fall 2026.

    Rename this file to hw12_<FirstName><LastName>.py before you submit it.

    In the last lectures we built classifiers out of weak ones with AdaBoost,
    its cascade and a decision tree, clustered and mapped data that lie on a
    manifold, and segmented pictures by cutting graphs.  This homework applies
    the first two to the crosswalks of Chicago seen from above, to points on
    a sphere and a Swiss roll and to the FacePix faces; the graph cuts, on
    Lincoln Park, are an optional bonus.

        Task 1    integral images and Haar features, AdaBoost with stumps,
                  the cascade, and a decision tree on the crosswalk patches
        Task 2    Phase 1 and Phase 2 of Kak's manifold clustering on a sphere,
                  ISOMAP on a Swiss roll, eigenfaces and a subspace per person,
                  and the neighbor graph and two maps of the faces
        Bonus     Felzenszwalb-Huttenlocher and the normalized cut on
                  seg_tile.png (optional)

    Libraries:  numpy, scipy, Pillow, matplotlib.  scipy.sparse,
                scipy.sparse.linalg.eigsh, scipy.sparse.csgraph.shortest_path
                and connected_components, np.linalg.eigh / svd,
                scipy.ndimage.gaussian_filter, scipy.cluster.vq.kmeans2,
                and scipy.stats.spearmanr are fine.  Not allowed: skimage, sklearn, cv2.

    The functions under "Given helpers" are already written; do not change
    them.  Fill in every place marked TODO and delete the NotImplementedError.
    Run check_setup() first: it checks that the data are where this file
    expects them and prints the versions your README asks for.  The functions
    task1(), task2() and bonus() print the first numbers of each task by
    calling your functions; add to them as you like, and make the figures the
    handout asks for.

    Keep the work inside functions and the calls behind the __main__ guard
    at the bottom.  The grader may import this file on a machine with no
    display and no data.

    Usage:      python hw12_skeleton.py [data_dir]
                data_dir defaults to hw12_data.
    Requires:   numpy, scipy, Pillow, matplotlib

    The FacePix faces in hw12_data/faces are for this course only; do not
    upload them or pass them on (faces/Readme.doc).

    Course policy on AI assistants applies to this file.  Your report opens
    with an "AI Usage: XX%" line, and any function here generated entirely by
    an AI assistant must say so in its docstring.
'''

import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import shortest_path, connected_components
from scipy.cluster.vq import kmeans2
from scipy.stats import spearmanr

##  --------------------------------------------------------------------------
##  Paths.  Keep the data path here at the top; main() lets a data_dir on the
##  command line replace DATA_DIR.
##  --------------------------------------------------------------------------

DATA_DIR = "hw12_data"
FILES = ["seg_tile.png", "crosswalks/train.npz", "crosswalks/test.npz", "faces/train/01_01.png",
         "faces/test/01_01.png"]


##  ============================================================================
##  Given helpers
##  ============================================================================

def load_rgb(name, data_dir=None):
    return np.asarray(Image.open(os.path.join(data_dir or DATA_DIR, name)).convert("RGB"))


def load_patches(split, data_dir=None):
    """The 20 x 20 gray patches of crosswalks/<split>.npz: X (n, 20, 20) uint8, y (n,) 0/1."""
    d = np.load(os.path.join(data_dir or DATA_DIR, "crosswalks", split + ".npz"))
    return d["X"], d["y"].astype(int)


def resize_rgb(img, w, h):
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BOX))


def colorize(labels, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(30, 255, (labels.max() + 1, 3)).astype(np.uint8)[labels]


def timed(f, *a, **k):
    t0 = time.perf_counter()
    r = f(*a, **k)
    return r, time.perf_counter() - t0


def haar_list(N=20, step=2, sizes=(1, 2, 3, 4, 6, 8)):
    """The Haar features of Task 1: (kind, x, y, w, h), with (w, h) the size of ONE rectangle.
    h2: two rectangles side by side (left - right); v2: one above the other (top - bottom);
    h3: three side by side (outer - middle); v3: three stacked (outer - middle)."""
    F = []
    for w in sizes:
        for h in sizes:
            for x in range(0, N, step):
                for y in range(0, N, step):
                    if x + 2 * w <= N and y + h <= N and h >= 2:
                        F.append(("h2", x, y, w, h))
                    if x + w <= N and y + 2 * h <= N and w >= 2:
                        F.append(("v2", x, y, w, h))
                    if x + 3 * w <= N and y + h <= N and h >= 4 and w <= 4:
                        F.append(("h3", x, y, w, h))
                    if x + w <= N and y + 3 * h <= N and w >= 4 and h <= 4:
                        F.append(("v3", x, y, w, h))
    return F


def normalize_patches(X):
    X = X.astype(np.float64)
    return (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 8.0)


def rect_sum(ii, x, y, w, h):
    return ii[:, y + h, x + w] - ii[:, y, x + w] - ii[:, y + h, x] + ii[:, y, x]


class StumpData:
    """Sorts every feature once. valid[k, j] is False when the k-th and (k+1)-th sorted values of
    feature j are equal: no threshold separates tied samples."""
    def __init__(self, Fx):
        self.Fx = Fx
        self.order = np.argsort(Fx, axis=0, kind="stable")
        self.fs = np.take_along_axis(Fx, self.order, 0)
        self.valid = np.vstack([self.fs[1:] > self.fs[:-1], np.zeros((1, Fx.shape[1]), bool)])


def stump(Fx, j, theta, p):
    """1 where h(x) = +1 (p f_j(x) < p theta), 0 where h(x) = -1."""
    return (p * Fx[:, j] < p * theta).astype(int)


def rates(p, y):
    tp = ((p == 1) & (y == 1)).sum()
    fp = ((p == 1) & (y == 0)).sum()
    return dict(acc=(p == y).mean(), prec=tp / max(p.sum(), 1), rec=tp / y.sum(),
                fpr=fp / (y == 0).sum(), fnr=1 - tp / y.sum(), fp=int(fp), fn=int(y.sum() - tp))


def tree_leaves(node):
    return 1 if node["leaf"] else tree_leaves(node["left"]) + tree_leaves(node["right"])


def sphere_clusters(n=300, seed=0, spread=(0.35, 0.08)):
    """Three elongated Gaussian clusters on the unit sphere, as in the data of Kak's manifold tutorial:
    n points each, spread (radians) along a random direction and across it, pushed back onto the sphere.
    Returns X (3n, 3) and the labels y (3n,)."""
    rng = np.random.default_rng(seed)
    cen = np.array([[1, 0, 0.2], [-0.5, 0.8, -0.2], [-0.4, -0.8, 0.5]], float)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    X, y = [], []
    for c, m in enumerate(cen):
        a = np.cross(m, [0, 0, 1]); a /= np.linalg.norm(a)
        b = np.cross(m, a)
        th = rng.uniform(0, np.pi)
        u = np.cos(th) * a + np.sin(th) * b
        v = np.cross(m, u)
        g = rng.normal(size=(n, 2)) * np.array(spread)
        P = m + g[:, :1] * u + g[:, 1:] * v
        X.append(P / np.linalg.norm(P, axis=1, keepdims=True))
        y += [c] * n
    return np.vstack(X), np.array(y)


def swiss_roll(n=600, seed=0, noise=0.05):
    """The Swiss roll of Tenenbaum et al. (600 points, as in the tutorial): X (n, 3), the position t along
    the roll and the height h. The roll is a two-dimensional sheet rolled up in three dimensions."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(size=n))
    h = 21 * rng.uniform(size=n)
    X = np.c_[t * np.cos(t), h, t * np.sin(t)] + rng.normal(scale=noise, size=(n, 3))
    return X, t, h


def load_faces(size=32, data_dir=None):
    """The FacePix faces of faces/train and faces/test (30 people, 21 pictures each per set): every picture
    in gray, reduced to size x size by box averaging, made zero-mean and scaled to unit length.
    Returns X (1260, size*size), the person y (0..29) and train (True for the training set)."""
    from glob import glob
    X, y, train = [], [], []
    for sp in ("train", "test"):
        for p in sorted(glob(os.path.join(data_dir or DATA_DIR, "faces", sp, "*.png"))):
            v = np.asarray(Image.open(p).convert("L").resize((size, size), Image.BOX), float).ravel()
            v -= v.mean()
            X.append(v / np.linalg.norm(v))
            y.append(int(os.path.basename(p)[:2]) - 1)
            train.append(sp == "train")
    return np.array(X), np.array(y), np.array(train)


def pairwise_distances(X):
    """Euclidean distances between the rows of X, through the Gram matrix (no n x n x D array)."""
    sq = (X ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))


def purity(labels, y):
    """Fraction of the points that carry the majority class of their cluster."""
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)


def fit_subspace(Xc, P):
    mu = Xc.mean(0)
    _, _, Vt = np.linalg.svd(Xc - mu, full_matrices=False)
    return mu, Vt[:P].T


def recon_error(X, mu, B):
    R = (X - mu) - ((X - mu) @ B) @ B.T
    return (R ** 2).sum(1)


def ncut_value(W, m):
    cut = W[m][:, ~m].sum()
    return cut / W[m].sum() + cut / W[~m].sum()


def trivial_eigvec_check(W):
    """Residual of L_sym u = 0 for u = D^{1/2} 1 and for u = D^{-1/2} 1 (both normalized)."""
    d = np.asarray(W.sum(1)).ravel()
    Dh = sparse.diags(1 / np.sqrt(d))
    L = sparse.eye(W.shape[0]) - Dh @ W @ Dh
    out = []
    for u in (np.sqrt(d), 1 / np.sqrt(d)):
        u = u / np.linalg.norm(u)
        out.append(np.linalg.norm(L @ u))
    return out


def check_setup():
    """Check that the data are where this file expects them, and print the versions for your README."""
    import platform
    import scipy
    import matplotlib
    import PIL
    missing = [f for f in FILES if not os.path.exists(os.path.join(DATA_DIR, f))]
    print("data in %s: %s" % (DATA_DIR, "all %d files found" % len(FILES) if not missing else "MISSING " + ", ".join(missing)))
    print("Python %s, NumPy %s, SciPy %s, Pillow %s, Matplotlib %s"
          % (platform.python_version(), np.__version__, scipy.__version__, PIL.__version__, matplotlib.__version__))


##  ============================================================================
##  Task 1: crosswalks with AdaBoost
##  ============================================================================

def integral_images(X):
    """Integral images (n, N+1, N+1) with a zero first row and column. Generated by an AI assistant."""
    return np.pad(X, ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)


def haar_features(X, F):
    """Haar features of the normalized patches, per rectangle area. Generated by an AI assistant."""
    ii = integral_images(normalize_patches(X))
    out = np.empty((len(X), len(F)))
    for k, (kind, x, y, w, h) in enumerate(F):
        dx, dy = (w, 0) if kind[0] == "h" else (0, h)
        first = rect_sum(ii, x, y, w, h)
        second = rect_sum(ii, x + dx, y + dy, w, h)
        if kind[1] == "2":
            value = first - second
        else:
            value = first + rect_sum(ii, x + 2 * dx, y + 2 * dy, w, h) - second
        out[:, k] = value / (w * h)
    return out


def best_stump(S, y, D):
    """Stump with the smallest weighted error, (j, theta, p, error). Generated by an AI assistant."""
    pos, neg = D * (y == 1), D * (y == 0)
    below_pos = np.cumsum(pos[S.order], axis=0)
    below_neg = np.cumsum(neg[S.order], axis=0)
    err = np.stack([pos.sum() - below_pos + below_neg,       # p = +1
                    neg.sum() - below_neg + below_pos])      # p = -1
    err[:, ~S.valid] = np.inf
    s, k, j = np.unravel_index(np.argmin(err), err.shape)
    theta = 0.5 * (S.fs[k, j] + S.fs[k + 1, j])
    return int(j), float(theta), 1 if s == 0 else -1, float(err[s, k, j])


def boost_round(S, y, D):
    """One AdaBoost round: (j, theta, p, eps, alpha) and the new weights. Generated by an AI assistant."""
    D = D / D.sum()
    j, theta, p, eps = best_stump(S, y, D)
    eps = float(np.clip(eps, 1e-10, 1 - 1e-10))
    alpha = 0.5 * np.log((1 - eps) / eps)
    h = 2 * stump(S.Fx, j, theta, p) - 1
    D = D * np.exp(-alpha * (2 * y - 1) * h)
    return (j, theta, p, eps, alpha), D / D.sum()


def initial_weights(y, init):
    """Balanced (Viola and Jones) or uniform start. Generated by an AI assistant."""
    if init == "uniform":
        return np.full(len(y), 1.0 / len(y))
    n_pos = (y == 1).sum()
    return np.where(y == 1, 0.5 / n_pos, 0.5 / (len(y) - n_pos))


def adaboost(S, y, T, log=None, init="balanced"):
    """Discrete AdaBoost, list of (j, theta, p, alpha). Generated by an AI assistant."""
    D, H = initial_weights(y, init), []
    for t in range(1, T + 1):
        (j, theta, p, eps, alpha), D = boost_round(S, y, D)
        H.append((j, theta, p, alpha))
        if log is not None:
            log.append((t, j, theta, p, eps, alpha))
    return H


def strong_score(Fx, H):
    """sum_t alpha_t h_t(x). Generated by an AI assistant."""
    score = np.zeros(len(Fx))
    for j, theta, p, alpha in H:
        score += alpha * (2 * stump(Fx, j, theta, p) - 1)
    return score


def train_stage(Fx, y, tpr_min=0.99, fpr_max=0.7, T_max=30):
    """One cascade stage, (H, threshold, FPR, TPR). Generated by an AI assistant."""
    S, D, H = StumpData(Fx), initial_weights(y, "balanced"), []
    for _ in range(T_max):
        (j, theta, p, _, alpha), D = boost_round(S, y, D)
        H.append((j, theta, p, alpha))
        score = strong_score(Fx, H)
        pos = np.sort(score[y == 1])
        d = pos[int(np.floor((1 - tpr_min) * len(pos) + 1e-9))]
        fpr = (score[y == 0] >= d).mean()
        if fpr <= fpr_max:
            break
    return H, float(d), float(fpr), float((score[y == 1] >= d).mean())


def train_cascade(Fx, y, n_stages=10, verbose=True, **kw):
    """Cascade of stages, (C, log). Generated by an AI assistant."""
    keep, C, log = np.arange(len(y)), [], []
    for stage in range(1, n_stages + 1):
        if (y[keep] == 0).sum() < 20:
            break
        H, d, fpr, tpr = train_stage(Fx[keep], y[keep], **kw)
        C.append((H, d))
        keep = keep[strong_score(Fx[keep], H) >= d]
        row = (stage, len(H), tpr, fpr, int((y[keep] == 0).sum()), int((y[keep] == 1).sum()))
        log.append(row)
        if verbose:
            print("stage %2d: %2d stumps, TPR %.3f, FPR %.3f, %d negatives, %d positives left" % row)
    return C, log


def cascade_predict(Fx, C, upto=None):
    """1 for rows that pass the first `upto` stages. Generated by an AI assistant."""
    passed = np.ones(len(Fx), bool)
    for H, d in C[:upto]:
        passed &= strong_score(Fx, H) >= d
    return passed.astype(int)


def entropy(y):
    """Entropy in bits of a 0/1 label vector. Generated by an AI assistant."""
    if len(y) == 0:
        return 0.0
    q = np.mean(y)
    return float(-sum(v * np.log2(v) for v in (q, 1 - q) if v > 0))


def build_tree(Fx, y, depth=0, max_depth=4, min_leaf=20, n_thr=32, entropy_threshold=0.01):
    """Decision tree by information gain. Generated by an AI assistant."""
    n, pos = len(y), int(y.sum())
    node = dict(n=n, pos=pos, leaf=True, label=int(2 * pos > n))
    H = entropy(y)
    if depth >= max_depth or H == 0:
        return node
    best = (-np.inf, None, None)
    for j in range(Fx.shape[1]):
        for t in np.unique(np.quantile(Fx[:, j], np.linspace(0, 1, n_thr + 2)[1:-1])):
            left = Fx[:, j] <= t
            nl = left.sum()
            if min(nl, n - nl) < min_leaf:
                continue
            gain = H - (nl * entropy(y[left]) + (n - nl) * entropy(y[~left])) / n
            if gain > best[0]:
                best = (gain, j, t)
    gain, j, t = best
    if j is None or gain < entropy_threshold:
        return node
    left = Fx[:, j] <= t
    args = (depth + 1, max_depth, min_leaf, n_thr, entropy_threshold)
    node.update(leaf=False, j=j, t=float(t), gain=float(gain),
                left=build_tree(Fx[left], y[left], *args),
                right=build_tree(Fx[~left], y[~left], *args))
    return node


def tree_predict(node, Fx):
    """Labels 0/1; left when Fx[:, j] <= t. Generated by an AI assistant."""
    if node["leaf"]:
        return np.full(len(Fx), node["label"])
    out = np.empty(len(Fx), int)
    left = Fx[:, node["j"]] <= node["t"]
    out[left] = tree_predict(node["left"], Fx[left])
    out[~left] = tree_predict(node["right"], Fx[~left])
    return out


##  ============================================================================
##  Task 2: clustering and mapping data on a manifold
##  ============================================================================

def phase1(X, K, P=2, seed=0, delta=1e-4, max_iter=50):
    """Kak's Phase 1 with K clusters and P-dimensional subspaces. Pick K data points at random as seeds
    (rng.choice(len(X), K, replace=False)) and give every point to its nearest seed. Then repeat: fit a
    P-dimensional PCA subspace through the mean of every cluster; give every point to the subspace with
    the smallest reconstruction error (Eq. (6) and (9) of the tutorial); stop when the total error
    drops by less than delta, or after max_iter passes. A cluster with P points or fewer gets no subspace.
    Returns the labels renumbered 0, 1, ..., the total error and the number of passes."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    rng = np.random.default_rng(seed)

    # 1. Pick K seeds at random and assign each point to its nearest seed
    seed_idx = rng.choice(n, K, replace=False)
    seeds = X[seed_idx]  # (K, d)
    
    # Squared Euclidean distance to each seed: (n, K)
    dist_sq = np.sum((X[:, None, :] - seeds[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dist_sq, axis=1)

    prev_total_error = np.inf
    total_error = np.inf
    n_passes = 0

    for p_iter in range(1, max_iter + 1):
        n_passes = p_iter
        
        # Matrix of squared reconstruction errors for every point against every cluster
        recon_errors = np.full((n, K), np.inf, dtype=float)

        # 2. Fit a P-dimensional PCA subspace through the mean of each valid cluster
        for k in range(K):
            cluster_pts = X[labels == k]
            # A cluster with P points or fewer gets no subspace
            if len(cluster_pts) <= P:
                continue

            mean_k = np.mean(cluster_pts, axis=0)
            centered_cluster = cluster_pts - mean_k

            # Top P principal directions via SVD (rows of Vt are orthonormal eigenvectors)
            _, _, Vt = np.linalg.svd(centered_cluster, full_matrices=False)
            U_k = Vt[:P]  # shape: (P, d)

            # 3. Compute reconstruction error for ALL points on subspace k
            # x_centered = X - mean_k; projection = (x_centered @ U_k.T) @ U_k
            # Squared residual norm: ||x_centered||^2 - ||x_centered @ U_k.T||^2
            diff = X - mean_k
            proj_coords = diff @ U_k.T
            sq_err = np.sum(diff ** 2, axis=1) - np.sum(proj_coords ** 2, axis=1)
            recon_errors[:, k] = np.maximum(sq_err, 0.0)

        # Guard in case every cluster had <= P points
        if np.all(np.isinf(recon_errors)):
            total_error = np.inf
            break

        # 4. Assign every point to the subspace with the smallest reconstruction error
        labels = np.argmin(recon_errors, axis=1)
        total_error = float(np.sum(np.min(recon_errors, axis=1)))

        # 5. Stop when total error drops by less than delta
        if (prev_total_error - total_error) < delta:
            break
        prev_total_error = total_error

    # 6. Renumber active cluster labels cleanly to 0, 1, ...
    _, labels = np.unique(labels, return_inverse=True)

    return labels, float(total_error), n_passes


def cluster_similarity(X, lab, P=2):
    """The Phase 2 graph: one node per cluster. The tutorial combines two criteria, the reconstruction
    error of each cluster's points in the other's subspace and the distance between the means. Here:
    s_ab = (e_ab + e_ba)/2 with e_ab the mean error of the points of b in the subspace of a, m_ab the
    squared distance between the means, and w_ab = exp(-s_ab/s_med - m_ab/m_med), the medians taken over
    a != b; w_aa = 0. Returns W (K x K).
    Generated by an AI assistant."""
    ids = np.unique(lab)
    fits = [fit_subspace(X[lab == c], P) for c in ids]
    e = np.array([[recon_error(X[lab == b], *fits[a]).mean() for b in ids.tolist()] for a in range(len(ids))])
    s = (e + e.T) / 2
    mu = np.array([f[0] for f in fits])
    m = ((mu[:, None] - mu[None]) ** 2).sum(-1)
    off = ~np.eye(len(ids), dtype=bool)
    W = np.exp(-s / np.median(s[off]) - m / np.median(m[off]))
    np.fill_diagonal(W, 0)
    return W


def small_ncut(W):
    """Two-way normalized cut of a small dense graph, the cut of the handout's Notation: z = D^-1/2 v_2 of L_sym, and of the
    splits {z > t} at every value t of z (the largest excluded) the one with the smallest Ncut.
    Returns the mask and its Ncut."""
    ##  TODO (2(a)): np.linalg.eigh; try every value of z (the largest excluded) as the split.
    #raise NotImplementedError
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    
    # 1. Compute degree vector d and symmetric normalized Laplacian L_sym = I - D^-1/2 W D^-1/2
    d = np.sum(W, axis=1)
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    
    # Efficiently form D^-1/2 W D^-1/2 via broadcasting
    W_norm = W * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    L_sym = np.eye(n) - W_norm
    
    # 2. Eigendecomposition of symmetric matrix L_sym (eigenvalues sorted ascending)
    # Index 1 corresponds to the second smallest eigenvector v_2 (Fiedler vector)
    _, eigvecs = np.linalg.eigh(L_sym)
    v2 = eigvecs[:, 1]
    
    # 3. Transform back to generalized eigenvector z = D^-1/2 v_2
    z = d_inv_sqrt * v2
    
    # 4. Sweep candidate thresholds t in unique(z), excluding the largest value
    unique_z = np.unique(z)
    thresholds = unique_z[:-1]
    
    total_vol = np.sum(d)
    best_ncut = np.inf
    best_mask = np.zeros(n, dtype=bool)
    
    for t in thresholds:
        mask = z > t
        
        # Ensure both partitions A and ~A are non-empty
        if not np.any(mask) or np.all(mask):
            continue
            
        vol_A = np.sum(d[mask])
        vol_B = total_vol - vol_A
        
        if vol_A == 0.0 or vol_B == 0.0:
            continue
            
        # cut(A, B) = sum_{i in A, j in B} W_ij
        cut_AB = np.sum(W[np.ix_(mask, ~mask)])
        
        # Ncut(A, B) = cut(A, B) / assoc(A, V) + cut(A, B) / assoc(B, V)
        ncut = cut_AB * (1.0 / vol_A + 1.0 / vol_B)
        
        if ncut < best_ncut:
            best_ncut = float(ncut)
            best_mask = mask
            
    return best_mask, best_ncut

def phase2(X, lab, K, P=2):
    """Merge the Phase 1 clusters into K groups: start with one group of all the clusters and, until there
    are K groups, split the group whose two-way normalized cut (small_ncut on its rows and columns of W)
    is the smallest. Returns the point labels 0..K-1, the list of groups (cluster indices) and W."""
    ##  TODO (2(a))
    #raise NotImplementedError
    labels_phase1 = np.asarray(lab, dtype=int)
    W = cluster_similarity(X, labels_phase1, P)
    M = W.shape[0]
    
    def _eval_group(cluster_indices):
        """Evaluates best 2-way Ncut split for a group of >= 2 clusters."""
        if len(cluster_indices) < 2:
            return np.inf, None, None
            
        W_sub = W[np.ix_(cluster_indices, cluster_indices)]
        mask, ncut = small_ncut(W_sub)
        
        # Ensure valid non-empty split
        if not np.any(mask) or np.all(mask):
            return np.inf, None, None
            
        left_group = cluster_indices[mask]
        right_group = cluster_indices[~mask]
        return float(ncut), left_group, right_group

    # Start with one group containing all Phase 1 cluster indices
    initial_group = np.arange(M, dtype=int)
    
    # Each entry stores: (ncut_cost, group_indices, left_split, right_split)
    active_groups = [_eval_group(initial_group) + (initial_group,)]
    # Reorder tuple cleanly: (ncut, group, left, right)
    ncut0, left0, right0 = _eval_group(initial_group)
    active_groups = [(ncut0, initial_group, left0, right0)]
    
    # Repeatedly split the group with the smallest two-way Ncut until K groups exist
    while len(active_groups) < K:
        # Pick the group with minimum Ncut
        best_idx = int(np.argmin([g[0] for g in active_groups]))
        best_ncut, _, left_grp, right_grp = active_groups[best_idx]
        
        # Stop early if no remaining group can be validly split
        if np.isinf(best_ncut) or left_grp is None or right_grp is None:
            break
            
        # Replace the chosen group with its two child groups
        active_groups.pop(best_idx)
        
        ncut_l, ll, lr = _eval_group(left_grp)
        ncut_r, rl, rr = _eval_group(right_grp)
        
        active_groups.append((ncut_l, left_grp, ll, lr))
        active_groups.append((ncut_r, right_grp, rl, rr))
        
    # Extract the list of cluster index groups
    groups = [g[1].tolist() for g in active_groups]
    
    # Map every data point's Phase 1 cluster ID to its new group ID (0..K-1)
    cluster_to_group = np.zeros(M, dtype=int)
    for group_id, cluster_list in enumerate(groups):
        cluster_to_group[cluster_list] = group_id
        
    point_labels = cluster_to_group[labels_phase1]
    
    return point_labels, groups, W

def isomap(X, eps=None, d_max=4, k=None):
    """ISOMAP as in the tutorial: join the points closer than eps (or, with k, each point to its k nearest
    neighbors, both directions), edge length = Euclidean distance; geodesic distances D_G by all-pairs
    shortest paths; classical MDS on D_G. Returns the (n, d_max) embedding (eigenvectors scaled by the
    square roots of their eigenvalues) and the normalized stress E(d) = ||D_G - D_Y(d)||_F / ||D_G||_F
    (Eq. (13)) for d = 1..d_max. Raises ValueError when the graph is not connected."""
    ##  TODO (2(b)): D = pairwise_distances(X); np.inf where there is no edge; shortest_path(G, directed=False).
    #raise NotImplementedError
    if (eps is None) == (k is None):
        raise ValueError("Specify exactly one of 'eps' or 'k'.")
        
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    
    # 1. Pairwise Euclidean distance matrix
    dist_mat = pairwise_distances(X)
    np.fill_diagonal(dist_mat, 0.0)
    
    # 2. Build symmetric neighborhood graph with edge length = Euclidean distance
    adj = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(adj, 0.0)
    
    if eps is not None:
        # Join points strictly closer than eps (change < to <= if inclusive)
        mask = (dist_mat < eps) & (dist_mat > 0.0)
        adj[mask] = dist_mat[mask]
    else:
        # Join each point to its k nearest neighbors in both directions (undirected)
        for i in range(n):
            # argsort ascending; index 0 is self (distance 0), take indices 1..k
            nn_idx = np.argsort(dist_mat[i])[1 : k + 1]
            adj[i, nn_idx] = dist_mat[i, nn_idx]
            adj[nn_idx, i] = dist_mat[nn_idx, i]
            
    # 3. Geodesic distances D_G via all-pairs shortest paths
    D_G = shortest_path(adj, directed=False, unweighted=False)
    
    if np.any(np.isinf(D_G)):
        raise ValueError("Neighborhood graph is not connected.")
        
    # 4. Classical MDS on D_G
    # Double-centering: B = -1/2 * H * D_G^2 * H, where H = I - (1/n) 11^T
    D_sq = D_G ** 2
    row_mean = np.mean(D_sq, axis=1, keepdims=True)
    col_mean = np.mean(D_sq, axis=0, keepdims=True)
    total_mean = np.mean(D_sq)
    B = -0.5 * (D_sq - row_mean - col_mean + total_mean)
    
    # Eigendecomposition of symmetric matrix B (sort descending)
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    
    # Keep top d_max components; clamp tiny negative numerical noise to 0
    top_vals = np.maximum(eigvals[:d_max], 0.0)
    top_vecs = eigvecs[:, :d_max]
    
    # Embedding Y: eigenvectors scaled by sqrt of their eigenvalues
    Y = top_vecs * np.sqrt(top_vals)[None, :]
    
    # 5. Normalized stress E(d) = ||D_G - D_Y(d)||_F / ||D_G||_F for d = 1..d_max
    norm_DG = np.linalg.norm(D_G, ord="fro")
    stress = np.zeros(d_max, dtype=float)
    
    for d in range(1, d_max + 1):
        D_Y = pairwise_distances(Y[:, :d])
        stress[d - 1] = np.linalg.norm(D_G - D_Y, ord="fro") / norm_DG
        
    return Y, stress

def eigenfaces(Xtr, d):
    """PCA of the training faces: the mean and the first d principal directions (d, D), from the SVD of the
    centered data (or the N x N trick of Homework 11)."""
    ##  TODO (2(c))
    #raise NotImplementedError
    X = np.asarray(Xtr, dtype=float)
    N, D = X.shape
    
    # 1. Mean face and centered data matrix
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    
    if N < D:
        # 2a. N x N Gram matrix trick (Eigenfaces): C_small = X_c @ X_c^T (shape N x N)
        gram = X_centered @ X_centered.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        
        # Sort eigenvalues and eigenvectors in descending order
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order][:d]
        U_d = eigvecs[:, order][:, :d]  # shape: (N, d)
        
        # Map back to D-dimensional space: V_d^T = U_d^T @ X_centered, then normalize rows
        components = U_d.T @ X_centered  # shape: (d, D)
        norms = np.linalg.norm(components, axis=1, keepdims=True)
        components = np.where(norms > 1e-12, components / norms, 0.0)
    else:
        # 2b. Standard thin SVD of centered data: X_centered = U @ S @ Vt
        # Rows of Vt are already unit-norm principal directions in descending order
        _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
        components = Vt[:d]  # shape: (d, D)
        
    return mean, components

def nn_classify(A, ya, B):
    """1-nearest-neighbor labels of the rows of B among the rows of A (labels ya)."""
    ##  TODO (2(c))
    #raise NotImplementedError
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    ya = np.asarray(ya)
    
    # Squared Euclidean distance matrix of shape (n_query, n_train):
    # ||b - a||^2 = ||b||^2 + ||a||^2 - 2 (B @ A.T)
    b_sq = np.sum(B ** 2, axis=1, keepdims=True)   # (n_query, 1)
    a_sq = np.sum(A ** 2, axis=1, keepdims=True).T # (1, n_train)
    dist_sq = b_sq + a_sq - 2.0 * (B @ A.T)
    
    nearest_idx = np.argmin(dist_sq, axis=1)
    return ya[nearest_idx]

def nearest_subspace(Xtr, ytr, Xte, P):
    """Fit a P-dimensional subspace through the mean of each person's training faces (P = 0: the mean
    alone) and give each test face to the person whose subspace has the smallest reconstruction error."""
    ##  TODO (2(c)): fit_subspace() and recon_error() are given.
    #raise NotImplementedError
    X_train = np.asarray(Xtr, dtype=float)
    y_train = np.asarray(ytr)
    X_test = np.asarray(Xte, dtype=float)
    
    classes = np.unique(y_train)
    n_test = X_test.shape[0]
    n_classes = len(classes)
    
    # Matrix of squared reconstruction errors: shape (n_test, n_classes)
    recon_errors = np.empty((n_test, n_classes), dtype=float)
    
    for idx, c in enumerate(classes):
        X_c = X_train[y_train == c]
        mean_c = np.mean(X_c, axis=0)
        
        # Centered test faces relative to person c's mean: (n_test, D)
        diff = X_test - mean_c
        sq_dist_to_mean = np.sum(diff ** 2, axis=1)
        
        if P == 0:
            # P = 0: distance to the class mean alone
            recon_errors[:, idx] = sq_dist_to_mean
        else:
            # Center person c's training faces and extract top P principal directions
            X_c_centered = X_c - mean_c
            # Thin SVD returns at most min(n_c, D) rows in Vt
            _, _, Vt = np.linalg.svd(X_c_centered, full_matrices=False)
            U_c = Vt[:P]  # shape: (min(P, n_c, D), D)
            
            # Orthogonal reconstruction error: ||x - mu_c||^2 - ||(x - mu_c) @ U_c.T||^2
            proj_coords = diff @ U_c.T
            sq_err = sq_dist_to_mean - np.sum(proj_coords ** 2, axis=1)
            recon_errors[:, idx] = np.maximum(sq_err, 0.0)
            
    best_class_idx = np.argmin(recon_errors, axis=1)
    return classes[best_class_idx]

def knn_graph(X, k):
    """Symmetric k-nearest-neighbor graph: A[i, j] is True when j is among the k nearest neighbors of i or
    i among those of j (no self loops)."""
    ##  TODO (2(d))
    #raise NotImplementedError
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    
    if k <= 0 or n <= 1:
        return np.zeros((n, n), dtype=bool)
    k = min(k, n - 1)
    
    # 1. Pairwise Euclidean distance matrix with inf on the diagonal (prevents self-loops)
    dist_mat = pairwise_distances(X)
    np.fill_diagonal(dist_mat, np.inf)
    
    # 2. Directed k-NN mask: True if j is among the k nearest neighbors of i
    # argpartition finds the k smallest indices per row in O(n) time
    nn_idx = np.argpartition(dist_mat, kth=k - 1, axis=1)[:, :k]
    
    directed = np.zeros((n, n), dtype=bool)
    rows = np.arange(n)[:, None]
    directed[rows, nn_idx] = True
    
    # 3. Symmetrize so A[i, j] is True if either direction holds
    A = directed | directed.T
    return A

##  ============================================================================
##  Bonus: graph-based segmentation (optional)
##  ============================================================================

def fh_segment(img, k=300.0, min_size=50, sigma=0.8):
    """Felzenszwalb and Huttenlocher. 8-connected grid graph on the smoothed RGB picture, edge weight =
    Euclidean RGB distance. Edges in increasing order; merge C1, C2 when w <= MInt(C1, C2) =
    min(Int(C1) + k/|C1|, Int(C2) + k/|C2|). Afterwards merge components smaller than min_size
    across the lightest edges. Returns a label image 0..n-1."""
    ##  TODO (bonus (a)): edges once (four forward offsets), sorted; union-find; Int(union) = w; then the min_size pass.
    raise NotImplementedError


def ncut_affinity(img, r=4, sigma_I=0.15, sigma_X=3.0):
    """Shi and Malik, on the pixels of a small RGB picture: w_ij = exp(-||F_i - F_j||^2 / sigma_I^2) exp(-||X_i - X_j||^2 / sigma_X^2) for
    ||X_i - X_j|| <= r, F = RGB / 255. Sparse (HW x HW), no self loops."""
    ##  TODO (bonus (b)): loop over the offsets (dy, dx) with dy^2 + dx^2 <= r^2, not over the pixels.
    raise NotImplementedError


def ncut_bipartition(W, n_thresholds=19):
    """Second smallest eigenvector of L_sym = I - D^-1/2 W D^-1/2, z = D^-1/2 v, and the splitting
    value of z (among n_thresholds quantiles) with the smallest Ncut. Returns (mask, ncut, lambda_2)."""
    ##  TODO (bonus (b))
    raise NotImplementedError


def recursive_ncut(img, n_seg=8, max_ncut=0.2, min_size=60, r=4, sigma_I=0.15, sigma_X=3.0):
    """Split the largest segment again and again until n_seg segments, refusing splits with Ncut
    above max_ncut or a side smaller than min_size; a segment whose split is refused is terminal and is
    never tried again, and both sides of an accepted split can be split later. The graph is
    ncut_affinity(img, r, sigma_I, sigma_X). Returns the label image, the list of splits
    (segment size, size of the side where z is above the threshold, Ncut, lambda_2) and W."""
    ##  TODO (bonus (b)): W = ncut_affinity(img, r, sigma_I, sigma_X); W[ix][:, ix] is the subgraph of a segment.
    raise NotImplementedError


##  ============================================================================
##  The tasks
##  ============================================================================

def task1():
    """Task 1: (a) Haar features, (b) AdaBoost, (c) the cascade, (d) a decision tree.
    Generated by an AI assistant."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(tag, pred, y):
        r = rates(pred, y)
        print("%s acc %.3f prec %.3f rec %.3f" % (tag, r["acc"], r["prec"], r["rec"]))

    Xtr, ytr = load_patches("train")
    Xte, yte = load_patches("test")
    F = haar_list()
    Ftr, t = timed(haar_features, Xtr, F)
    Fte = haar_features(Xte, F)
    kinds = [f[0] for f in F]
    print("Task 1(a) %d features (%.2g s): %s" % (len(F), t, {k: kinds.count(k) for k in sorted(set(kinds))}))

    # five features of five patches against direct summation over the pixels
    Z, worst = normalize_patches(Xtr[:5]), 0.0
    for k in np.linspace(0, len(F) - 1, 5).astype(int):
        kind, x, y, w, h = F[k]
        dx, dy = (w, 0) if kind[0] == "h" else (0, h)
        for i in range(5):
            s = [Z[i, y + a * dy:y + a * dy + h, x + a * dx:x + a * dx + w].sum() for a in range(int(kind[1]))]
            value = (s[0] - s[1] if kind[1] == "2" else s[0] + s[2] - s[1]) / (w * h)
            worst = max(worst, abs(value - Ftr[i, k]))
    print("Task 1(a) largest difference from direct summation %.3e" % worst)

    S = StumpData(Ftr)
    log = []
    H, t = timed(adaboost, S, ytr, 50, log)
    print("Task 1(b) 50 rounds: %.2g s" % t)
    for r, j, theta, p, eps, alpha in log[:5]:
        print("   round %d: feature %d %s, theta %.4f, p %+d, eps %.4f, alpha %.4f"
              % (r, j, F[j], theta, p, eps, alpha))
    for T in (1, 5, 10, 20, 50):
        show("Task 1(b) T = %2d train:" % T, (strong_score(Ftr, H[:T]) > 0).astype(int), ytr)
        show("Task 1(b) T = %2d test: " % T, (strong_score(Fte, H[:T]) > 0).astype(int), yte)
    U = adaboost(S, ytr, 20, init="uniform")
    show("Task 1(b) uniform 20 test: ", (strong_score(Fte, U) > 0).astype(int), yte)

    (C, clog), t = timed(train_cascade, Ftr, ytr, 10, True, tpr_min=0.99, fpr_max=0.7, T_max=30)
    print("Task 1(c) training time %.2g s" % t)
    stages = np.arange(1, len(C) + 1)
    test = [rates(cascade_predict(Fte, C, k), yte) for k in stages]
    fpr_pred = np.cumprod([row[3] for row in clog])
    fnr_pred = 1 - np.cumprod([row[2] for row in clog])
    for k, r, fp, fn in zip(stages, test, fpr_pred, fnr_pred):
        print("   %2d stages: test FPR %.3f (predicted %.3f), FNR %.3f (predicted %.3f)"
              % (k, r["fpr"], fp, r["fnr"], fn))
    plt.figure(figsize=(7, 4.5))
    plt.plot(stages, [r["fpr"] for r in test], "o-", label="test FPR")
    plt.plot(stages, [r["fnr"] for r in test], "s-", label="test FNR")
    plt.plot(stages, fpr_pred, "--", label="predicted FPR")
    plt.plot(stages, fnr_pred, "--", label="predicted FNR")
    plt.xlabel("number of stages")
    plt.ylabel("rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("task1c_cascade.png", dpi=200)
    plt.close()

    sel = sorted(set(row[1] for row in log[:20]))
    tree = build_tree(Ftr[:, sel], ytr, 0, 4, 20, 32, 0.01)
    print("Task 1(d) %d leaves; root feature %d %s, threshold %.4f, gain %.4f"
          % (tree_leaves(tree), sel[tree["j"]], F[sel[tree["j"]]], tree["t"], tree["gain"]))
    show("Task 1(d) tree train:", tree_predict(tree, Ftr[:, sel]), ytr)
    show("Task 1(d) tree test: ", tree_predict(tree, Fte[:, sel]), yte)


def task2():
    """Task 2: (a) Phase 1 and 2 on the sphere, (b) ISOMAP on the Swiss roll, (c), (d) the faces.
    Generated by an AI assistant."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name):
        plt.tight_layout()
        plt.savefig(name, dpi=200)
        plt.close()

    ##  (a) the sphere
    X, y = sphere_clusters()
    runs = {"Phase 1, K = 3": [], "Phase 1, K = 9": [], "K = 9 and Phase 2": [], "k-means": []}
    for s in range(20):
        lab9 = phase1(X, 9, 2, s)[0]
        runs["Phase 1, K = 3"].append(purity(phase1(X, 3, 2, s)[0], y))
        runs["Phase 1, K = 9"].append(purity(lab9, y))
        runs["K = 9 and Phase 2"].append(purity(phase2(X, lab9, 3, 2)[0], y))
        runs["k-means"].append(purity(kmeans2(X, 3, seed=s, minit="++")[1], y))
    for name, p in runs.items():
        print("Task 2(a) %-18s mean purity %.3f, smallest %.3f, runs >= 0.95: %d"
              % (name, np.mean(p), min(p), sum(v >= 0.95 for v in p)))
    lab3, lab6 = phase1(X, 3, 2, 0)[0], phase1(X, 6, 2, 0)[0]
    for K, lab in ((3, lab3), (6, lab6)):
        for c in np.unique(lab):
            print("   seed 0, K = %d, cluster %d: points of each class %s"
                  % (K, c, np.bincount(y[lab == c], minlength=3)))
    merged, groups, W = phase2(X, lab6, 3, 2)
    print("   W =")
    print(np.array2string(W, precision=3, suppress_small=True))
    print("   groups %s, purity %.3f" % (groups, purity(merged, y)))
    fig = plt.figure(figsize=(10, 9))
    panels = (("truth", y), ("Phase 1, K = 3", lab3), ("Phase 1, K = 6", lab6), ("Phase 2", merged))
    for i, (title, lab) in enumerate(panels):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        ax.scatter(*X.T, c=lab, cmap="tab10", vmin=0, vmax=9, s=5)
        ax.set_title(title)
    save("task2a_sphere.png")

    ##  (b) the Swiss roll
    Xs, t, _ = swiss_roll()

    def rho(Y):
        return max(abs(spearmanr(Y[:, i], t)[0]) for i in range(2))

    embed = {}
    for eps in (2, 4, 6, 8):
        try:
            Y, E = isomap(Xs, eps)
        except ValueError:
            print("Task 2(b) eps = %d: N/A (graph not connected)" % eps)
            continue
        embed[eps] = Y
        print("Task 2(b) eps = %d: E(1..4) = %s, |rho| = %.3f"
              % (eps, ", ".join("%.4g" % v for v in E), rho(Y)))
    D = pairwise_distances(Xs)
    np.fill_diagonal(D, 0.0)
    DG = shortest_path(np.where(D < 6, D, np.inf), directed=False)
    centered = Xs - Xs.mean(0)
    Yp = centered @ np.linalg.svd(centered, full_matrices=False)[2].T
    stress = [np.linalg.norm(DG - pairwise_distances(Yp[:, :d])) / np.linalg.norm(DG) for d in (1, 2, 3)]
    print("Task 2(b) PCA: stress for 1, 2, 3 coordinates %s, |rho| = %.3f"
          % (", ".join("%.4g" % v for v in stress), rho(Yp)))
    plt.figure(figsize=(13, 4))
    panels = [("PCA", Yp)] + [("ISOMAP, eps = %d" % e, embed[e]) for e in (6, 8) if e in embed]
    for i, (title, Y) in enumerate(panels):
        plt.subplot(1, len(panels), i + 1)
        plt.scatter(Y[:, 0], Y[:, 1], c=t, s=6)
        plt.title(title)
    save("task2b_swissroll.png")

    ##  (c) eigenfaces and a subspace per person
    Xf, yf, train = load_faces()
    Xtr, ytr, Xte, yte = Xf[train], yf[train], Xf[~train], yf[~train]
    dims, Ps = (1, 2, 3, 5, 8, 12, 20), (0, 1, 2, 3, 5)
    mu, V = eigenfaces(Xtr, max(dims))
    var = np.linalg.svd(Xtr - mu, compute_uv=False) ** 2
    acc_d, acc_P = [], []
    for d in dims:
        acc_d.append((nn_classify((Xtr - mu) @ V[:d].T, ytr, (Xte - mu) @ V[:d].T) == yte).mean())
        print("Task 2(c) d = %2d: variance kept %.3f, 1-NN accuracy %.3f"
              % (d, var[:d].sum() / var.sum(), acc_d[-1]))
    for P in Ps:
        acc_P.append((nearest_subspace(Xtr, ytr, Xte, P) == yte).mean())
        print("Task 2(c) nearest subspace P = %d: accuracy %.3f" % (P, acc_P[-1]))
    plt.figure(figsize=(15, 2))
    for i, v in enumerate([mu] + list(V[:8])):
        plt.subplot(1, 9, i + 1)
        plt.imshow(v.reshape(32, 32), cmap="gray")
        plt.title("mean" if i == 0 else "eigenface %d" % i)
        plt.axis("off")
    save("task2c_eigenfaces.png")
    plt.figure(figsize=(9, 3.5))
    for i, (x, acc, label) in enumerate(((dims, acc_d, "eigenfaces d"), (Ps, acc_P, "subspace dimension P"))):
        plt.subplot(1, 2, i + 1)
        plt.plot(x, acc, "o-")
        plt.xlabel(label)
        plt.ylabel("test accuracy")
        plt.ylim(0, 1.05)
    save("task2c_accuracy.png")

    ##  (d) the neighbor graph and two maps
    for k in (4, 6, 10, 30):
        A = knn_graph(Xf, k)
        nc, lab = connected_components(sparse.csr_matrix(A), directed=False)
        i, j = np.nonzero(np.triu(A))
        print("Task 2(d) k = %2d: %d components, purity %.3f, %d edges between people"
              % (k, nc, purity(lab, yf), (yf[i] != yf[j]).sum()))
    Yi = isomap(Xf, k=30, d_max=5)[0]
    Ye = (Xf - mu) @ V.T
    for d in (2, 3, 5):
        for name, Y in (("ISOMAP", Yi), ("PCA", Ye)):
            acc = (nn_classify(Y[train, :d], ytr, Y[~train, :d]) == yte).mean()
            print("Task 2(d) 1-NN in %d %s coordinates: %.3f" % (d, name, acc))
    plt.figure(figsize=(13, 6))
    colors = plt.cm.hsv(yf / 30.0)
    for i, (title, Y) in enumerate((("PCA", Ye), ("ISOMAP, k = 30", Yi))):
        plt.subplot(1, 2, i + 1)
        plt.scatter(Y[train, 0], Y[train, 1], c=colors[train], s=10, marker="o", label="training")
        plt.scatter(Y[~train, 0], Y[~train, 1], c=colors[~train], s=14, marker="x", label="test")
        plt.title(title)
        plt.legend()
    save("task2d_maps.png")


def bonus():
    """Bonus (optional): (a) FH on seg_tile.png, (b) the normalized cut on its 90 x 60 reduction."""
    img = load_rgb("seg_tile.png")
    for k in (100, 300, 1000):
        lab, t = timed(fh_segment, img, k, 50, 0.8)
        print("Bonus (a) k = %4d: %d regions (%.1f s)" % (k, lab.max() + 1, t))
    ##  TODO bonus (a): the largest and median region sizes, the three label images (colorize()).
    small = resize_rgb(img, 90, 60)
    (nlab, log, W), t = timed(recursive_ncut, small, 8, 0.2, 60)
    print("Bonus (b) %d segments (%.1f s); ||L_sym u|| for D^1/2 1 and D^-1/2 1: %.2e %.2e"
          % (nlab.max() + 1, t, *trivial_eigvec_check(W)))
    for n, nm, nc, lam2 in log:
        print("   split %d -> %d + %d, Ncut %.4f, lambda_2 %.4f" % (n, nm, n - nm, nc, lam2))
    ##  TODO bonus (b): the weights and degrees, the run with sigma_I = 0.08, FH on small, the figure.


##  ============================================================================
##  Driver
##  ============================================================================

def main():
    global DATA_DIR
    if len(sys.argv) > 1:
        DATA_DIR = sys.argv[1]
    print("Setup")
    check_setup()
    task1()
    task2()


if __name__ == "__main__":
    main()
