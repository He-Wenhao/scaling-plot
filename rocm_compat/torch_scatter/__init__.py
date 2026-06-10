"""Pure-PyTorch drop-in shim for the subset of torch_scatter used by this
benchmark (scatter / segment_coo / segment_csr).

The upstream torch_scatter ships compiled CUDA/HIP kernels; those kernels do
not build cleanly against this machine's ROCm 6.4 toolchain (the bundled
torch is HIP 6.2).  Every function the benchmark actually calls
(scatter with reduce in {sum,add,mean,mul,min,max}, segment_coo, segment_csr)
is expressible with native torch ops that run on both CPU and ROCm GPUs, so
this shim is device-agnostic and GPU-correct.  It does NOT change the parallel
-scaling shape the benchmark measures.
"""
import torch

__version__ = "2.1.2+shim"

_REDUCE = {"sum": "sum", "add": "sum", "mean": "mean",
           "mul": "prod", "min": "amin", "max": "amax"}


def _broadcast(index, src, dim):
    if dim < 0:
        dim = src.dim() + dim
    if index.dim() == 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape)
    index = index.expand_as(src)
    return index, dim


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    index, dim = _broadcast(index, src, dim)
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0
    if out is None:
        size = list(src.shape)
        size[dim] = dim_size
        out = src.new_zeros(size)
    tred = _REDUCE[reduce]
    if tred == "sum":
        return out.scatter_add_(dim, index, src)
    if tred == "mean":
        out = out.scatter_add_(dim, index, src)
        cnt = out.new_zeros(out.shape).scatter_add_(dim, index, torch.ones_like(src))
        return out / cnt.clamp_(min=1)
    # prod / amin / amax via scatter_reduce_
    include_self = tred not in ("amin", "amax")
    return out.scatter_reduce_(dim, index, src, reduce=tred, include_self=include_self)


def segment_coo(src, index, out=None, dim_size=None, reduce="sum"):
    # reduce along the last dim of `index` (index is COO, assumed sorted but
    # the native scatter path does not require sortedness)
    dim = index.dim() - 1
    return scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce=reduce)


def segment_csr(src, indptr, out=None, reduce="sum"):
    dim = indptr.dim() - 1
    n = indptr.size(dim) - 1
    counts = indptr.narrow(dim, 1, n) - indptr.narrow(dim, 0, n)
    if indptr.dim() == 1:
        index = torch.repeat_interleave(
            torch.arange(n, device=src.device), counts)
        return scatter(src, index, dim=dim, out=out, dim_size=n, reduce=reduce)
    # general (rare) case: loop over leading dims
    raise NotImplementedError("segment_csr shim supports 1-D indptr only")


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    r = scatter(src, index, dim, out, dim_size, "max")
    return r, None


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    r = scatter(src, index, dim, out, dim_size, "min")
    return r, None
