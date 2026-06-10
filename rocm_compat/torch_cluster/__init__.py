"""Pure-PyTorch drop-in shim for torch_cluster.radius_graph.

The upstream torch_cluster ships compiled CUDA/HIP kernels (fps_hip.hip etc.)
that do not build against this machine's ROCm 6.4 toolchain.  The benchmark
only uses radius_graph to build a symmetric distance-cutoff graph on small
molecules, which a native pairwise-distance computation reproduces exactly
(for a symmetric cutoff the src/dst ordering of the two returned rows is
immaterial -- both directions of every edge are present).  Runs on CPU and
ROCm GPUs.
"""
import torch

__version__ = "1.6.3+shim"


def _unsupported(name):
    def _f(*a, **k):
        raise NotImplementedError(
            f"torch_cluster.{name} is not implemented in this pure-torch shim "
            f"(not used by this benchmark).")
    _f.__name__ = name
    return _f


# Importable names PyG references at load time but the benchmark never calls.
graclus_cluster = _unsupported("graclus_cluster")
grid_cluster = _unsupported("grid_cluster")
random_walk = _unsupported("random_walk")
fps = _unsupported("fps")
nearest = _unsupported("nearest")


@torch.no_grad()
def knn(x, y, k, batch_x=None, batch_y=None, cosine=False, num_workers=1, **kwargs):
    """Find for each element in `y` the `k` nearest points in `x`.

    Returns edge_index [2, y.size(0)*k] = [y_idx, x_idx]. Pure-torch shim.
    (Docstring intentionally omits the batch-size kwarg name so torch_geometric
    keeps its no-batch-size calling convention.)
    """
    if batch_x is None:
        batch_x = x.new_zeros(x.size(0), dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.size(0), dtype=torch.long)
    if cosine:
        xn = torch.nn.functional.normalize(x, dim=-1)
        yn = torch.nn.functional.normalize(y, dim=-1)
        dist = 1 - (yn @ xn.t())
    else:
        dist = torch.cdist(y, x)
    dist = dist.masked_fill(batch_y.view(-1, 1) != batch_x.view(1, -1), float("inf"))
    kk = min(k, x.size(0))
    idx = dist.topk(kk, dim=1, largest=False).indices  # [Ny, k]
    yi = torch.arange(y.size(0), device=x.device).view(-1, 1).expand_as(idx).reshape(-1)
    return torch.stack([yi, idx.reshape(-1)], dim=0)


@torch.no_grad()
def knn_graph(x, k, batch=None, loop=False, flow="source_to_target",
              cosine=False, num_workers=1, **kwargs):
    ei = knn(x, x, k + 1, batch, batch, cosine, num_workers)
    row, col = ei[0], ei[1]
    if not loop:
        mask = row != col
        row, col = row[mask], col[mask]
    return torch.stack([col, row] if flow == "source_to_target" else [row, col], dim=0)


@torch.no_grad()
def radius_graph(x, r, batch=None, loop=False, max_num_neighbors=32,
                 flow="source_to_target", num_workers=1, batch_size=None, **kwargs):
    """Return edge_index [2, E] of all ordered pairs (i, j) with
    ||x_i - x_j|| <= r, within the same batch, excluding self-loops unless
    loop=True, capped at max_num_neighbors neighbors per node (nearest kept).
    """
    device = x.device
    n = x.size(0)
    if batch is None:
        batch = x.new_zeros(n, dtype=torch.long)

    # pairwise squared distance
    dist2 = torch.cdist(x, x) ** 2
    r2 = float(r) ** 2

    same_batch = batch.view(-1, 1) == batch.view(1, -1)
    mask = (dist2 <= r2) & same_batch
    if not loop:
        mask.fill_diagonal_(False)

    # cap neighbours per (target) row, keeping the nearest ones
    if max_num_neighbors is not None and max_num_neighbors > 0:
        big = dist2.masked_fill(~mask, float("inf"))
        deg = mask.sum(dim=1)
        if int(deg.max()) > max_num_neighbors:
            k = max_num_neighbors
            # indices of the k smallest distances per row
            topk = big.topk(k, dim=1, largest=False).indices  # [n, k]
            keep = torch.zeros_like(mask)
            keep.scatter_(1, topk, True)
            mask = mask & keep

    row, col = mask.nonzero(as_tuple=True)  # row=target i, col=source j
    # torch_cluster's flow only relabels the two rows; for a symmetric cutoff
    # graph the edge multiset is identical either way.
    if flow == "source_to_target":
        edge_index = torch.stack([col, row], dim=0)
    else:
        edge_index = torch.stack([row, col], dim=0)
    return edge_index.to(device)


@torch.no_grad()
def radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32,
           num_workers=1, **kwargs):
    """Pairs (i in y, j in x) with ||y_i - x_j|| <= r. Returns [2, E] = [y_idx, x_idx]."""
    if batch_x is None:
        batch_x = x.new_zeros(x.size(0), dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.size(0), dtype=torch.long)
    dist2 = torch.cdist(y, x) ** 2
    mask = (dist2 <= float(r) ** 2) & (batch_y.view(-1, 1) == batch_x.view(1, -1))
    yi, xj = mask.nonzero(as_tuple=True)
    return torch.stack([yi, xj], dim=0)
