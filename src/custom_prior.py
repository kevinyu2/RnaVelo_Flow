"""
User-supplied transition priors for ContextFlow's relative-entropy OT ("PAER").

How the prior enters
--------------------
With ot_method = "sinkhorn_relative_entropy" each minibatch plan solves

    pi = argmin  <pi, M> + eps * KL(pi || Q)     s.t. pi 1 = a, pi^T 1 = b

and the solver builds K = Q * exp(-M / eps). Equivalently the prior adds  -eps * log Q  to the cost:
  * rescaling a whole row or column of Q changes nothing (absorbed by the Sinkhorn scalings),
    so only the *relative* preferences within Q matter;
  * its strength relative to the gene-expression cost is set by eps (entropy_reg) and by
    `prior_power` (gamma): Q -> Q**gamma multiplies the prior's cost by gamma.

File layout (written by build_prior.py / save_prior below)
-----------------------------------------------------------
prior_dir/
    meta.json              {"days": [...], "pairs": {"0->2": "prior_0_2.npy", ...}, "description": ...}
                           a pair may also map to the string "uniform": a neutral prior (all ones), which
                           gives exactly ordinary entropic OT; useful as a control
    cell_ids.npz           keys "t0", "t1", ...: obs_names of each time point, in h5ad order
    prior_<i>_<j>.npy      dense (n_i, n_j) float32, rows = cells of time i, cols = cells of time j
 or prior_<i>_<j>.npz      scipy.sparse CSR of the same shape

i, j are time-point indices: positions in the sorted list of unique obs['day'] values, i.e. the same
indexing as --train_idx / --test_idx. Rows/cols are cells in h5ad order within each day.
Entries are non-negative "preference" weights (they need not sum to 1). Zeros are allowed; they are
floored at `prior_floor` (relative to the batch max) so Sinkhorn stays finite.
"""
import json
import os

import numpy as np
from scipy import sparse


def save_prior(prior_dir, Q, i, j, cell_ids_by_time=None, days=None, description=None):
    """Save one (n_i x n_j) prior matrix and update meta.json.

    Q: dense ndarray, scipy.sparse matrix, or the string "uniform" (neutral prior, nothing stored).
    """
    os.makedirs(prior_dir, exist_ok=True)
    meta_path = os.path.join(prior_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"pairs": {}}
    if isinstance(Q, str):
        if Q != "uniform":
            raise ValueError("the only string prior is 'uniform'")
        fname = "uniform"
    elif sparse.issparse(Q):
        fname = f"prior_{i}_{j}.npz"
        sparse.save_npz(os.path.join(prior_dir, fname), Q.tocsr().astype(np.float32))
    else:
        Q = np.asarray(Q, dtype=np.float32)
        if (Q < 0).any() or not np.isfinite(Q).all():
            raise ValueError("prior entries must be finite and non-negative")
        fname = f"prior_{i}_{j}.npy"
        np.save(os.path.join(prior_dir, fname), Q)
    meta["pairs"][f"{i}->{j}"] = fname
    if days is not None:
        meta["days"] = [str(d) for d in days]
    if description is not None:
        meta["description"] = description
    json.dump(meta, open(meta_path, "w"), indent=2)
    if cell_ids_by_time is not None:
        np.savez(os.path.join(prior_dir, "cell_ids.npz"),
                 **{f"t{k}": np.asarray(v, dtype=str) for k, v in cell_ids_by_time.items()})


class CustomPrior:
    """Loads prior matrices lazily (memory-mapped) and serves minibatch sub-blocks."""

    @classmethod
    def from_matrix(cls, matrix, i, j, power=1.0, floor=1e-12, n_cells_by_time=None):
        """Use ONE matrix for time pair i -> j, without a prior folder.

        matrix: path to a .npy (dense) or .npz (scipy.sparse) file, or the string "uniform".
        n_cells_by_time: if given, the matrix shape is checked against (n_i, n_j).
        """
        self = cls.__new__(cls)
        self.prior_dir, self.power, self.floor, self._cache = None, float(power), float(floor), {}
        key = f"{int(i)}->{int(j)}"
        if matrix == "uniform":
            self._cache[key] = "uniform"
        elif str(matrix).endswith(".npz"):
            self._cache[key] = sparse.load_npz(matrix).tocsr()
        else:
            self._cache[key] = np.load(matrix, mmap_mode="r")
        self.meta = {"pairs": {key: str(matrix)}, "description": f"matrix {matrix} for time pair {key}"}
        Q = self._cache[key]
        if n_cells_by_time is not None and not isinstance(Q, str):
            want = (n_cells_by_time[i], n_cells_by_time[j])
            if tuple(Q.shape) != want:
                raise ValueError(f"prior matrix shape {tuple(Q.shape)} != (cells at time {i}, cells at time {j}) = {want}")
        return self

    def __init__(self, prior_dir, power=1.0, floor=1e-12, cell_ids_by_time=None):
        self.prior_dir = prior_dir
        self.power = float(power)
        self.floor = float(floor)
        meta_path = os.path.join(prior_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} not found; build priors with build_prior.py")
        self.meta = json.load(open(meta_path))
        self._cache = {}
        if cell_ids_by_time is not None:
            self.check_cell_ids(cell_ids_by_time)

    def check_cell_ids(self, cell_ids_by_time):
        """Fail loudly if the prior was built for a different cell order than the training data."""
        path = os.path.join(self.prior_dir, "cell_ids.npz")
        if not os.path.exists(path):
            print(f"[CustomPrior] warning: {path} missing, cannot verify cell order")
            return
        saved = np.load(path)
        for t, ids in cell_ids_by_time.items():
            key = f"t{t}"
            if key in saved and not np.array_equal(saved[key], np.asarray(ids, dtype=str)):
                raise ValueError(f"[CustomPrior] cell order for time {t} differs from the prior's; rebuild it")

    def has_pair(self, i, j):
        return f"{int(i)}->{int(j)}" in self.meta["pairs"]

    def _load(self, i, j):
        key = f"{int(i)}->{int(j)}"
        if key not in self._cache:
            if key not in self.meta["pairs"]:
                raise KeyError(f"[CustomPrior] no prior for time pair {key}; available: {list(self.meta['pairs'])}")
            entry = self.meta["pairs"][key]
            path = os.path.join(self.prior_dir, entry)
            if entry == "uniform":
                self._cache[key] = "uniform"
            elif path.endswith(".npz"):
                self._cache[key] = sparse.load_npz(path).tocsr()
            else:
                self._cache[key] = np.load(path, mmap_mode="r")
        return self._cache[key]

    def full(self, i, j, shape=None):
        Q = self._load(i, j)
        if isinstance(Q, str):
            return np.ones(shape)
        return Q.toarray() if sparse.issparse(Q) else np.asarray(Q)

    def batch(self, i, j, idx0, idx1):
        """Prior block for minibatch rows idx0 (cells of time i) and cols idx1 (cells of time j)."""
        Q = self._load(i, j)
        idx0, idx1 = np.asarray(idx0), np.asarray(idx1)
        if isinstance(Q, str):                      # "uniform": neutral prior
            return np.ones((len(idx0), len(idx1)))
        if sparse.issparse(Q):
            block = Q[idx0][:, idx1].toarray()
        else:
            block = np.asarray(Q[idx0])[:, idx1]
        block = block.astype(np.float64)
        # Row-wise normalization (row scale is irrelevant to the OT solution, but keeps numbers sane).
        # Rows with no support among this batch's targets carry no information -> neutral (all ones).
        rmax = block.max(1, keepdims=True)
        empty = ~(np.isfinite(rmax) & (rmax > 0))
        block = np.where(empty, 1.0, block / np.where(empty, 1.0, rmax))
        # floor zeros, apply strength, and keep exp() above float64 underflow (~1e-308) so Sinkhorn stays finite
        logq = np.log(np.maximum(block, self.floor)) * self.power
        return np.exp(np.maximum(logq, -460.0))
