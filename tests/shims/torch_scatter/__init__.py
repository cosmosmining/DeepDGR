"""Test-only stand-in for torch_scatter (see tests/shims/README.md), written with torch's own scatter ops.

Provides what this repository imports: scatter_sum / scatter_add, scatter_max and scatter_min (both return
(values, argindex) like torch_scatter: empty segments get value 0 and index src.size(dim)), scatter_softmax,
and scatter(..., reduce=sum|add|mean|max|min). Based on a smaller stand-in (scatter_sum, scatter_max without
argindex, scatter_softmax); extended for the argmax that util.write_CUGR_input uses and for scatter_min."""
import torch


def _bc(index, src, dim):
    if index.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape).expand_as(src)
    return index


def _size(index, dim_size):
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    return dim_size


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    dim = dim % src.dim()
    idx = _bc(index, src, dim)
    if out is None:
        shape = list(src.shape)
        shape[dim] = _size(index, dim_size)
        out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    return out.scatter_add(dim, idx, src)


scatter_add = scatter_sum


def _scatter_arg(src, index, dim, out, dim_size, reduce):
    dim = dim % src.dim()
    idx = _bc(index, src, dim)
    shape = list(src.shape)
    shape[dim] = _size(index, dim_size)
    base = torch.zeros(shape, dtype=src.dtype, device=src.device) if out is None else out
    val = base.scatter_reduce(dim, idx, src, reduce=reduce, include_self=out is not None)
    n = src.shape[dim]
    pshape = [1] * src.dim()
    pshape[dim] = -1
    pos = torch.arange(n, device=src.device).view(pshape).expand_as(src)
    hit = src == val.gather(dim, idx)
    cand = torch.where(hit, pos, torch.full_like(pos, n))
    arg = torch.full(shape, n, dtype=torch.long, device=src.device)
    arg = arg.scatter_reduce(dim, idx, cand, reduce="amin", include_self=True)
    return val, arg


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_arg(src, index, dim, out, dim_size, "amax")


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_arg(src, index, dim, out, dim_size, "amin")


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    dim = dim % src.dim()
    s = scatter_sum(src, index, dim, out, dim_size)
    c = scatter_sum(torch.ones_like(src), index, dim, None, s.shape[dim])
    return s / c.clamp_min(1)


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if reduce in ("sum", "add"):
        return scatter_sum(src, index, dim, out, dim_size)
    if reduce == "mean":
        return scatter_mean(src, index, dim, out, dim_size)
    if reduce == "max":
        return scatter_max(src, index, dim, out, dim_size)[0]
    if reduce == "min":
        return scatter_min(src, index, dim, out, dim_size)[0]
    raise ValueError(f"stand-in scatter: reduce={reduce!r} not provided")


def scatter_softmax(src, index, dim=-1, dim_size=None):
    dim = dim % src.dim()
    idx = _bc(index, src, dim)
    mx = scatter_max(src.detach(), index, dim, None, dim_size)[0]
    ex = (src - mx.gather(dim, idx)).exp()
    den = scatter_sum(ex, index, dim, None, mx.shape[dim])
    return ex / den.gather(dim, idx).clamp_min(1e-16)
