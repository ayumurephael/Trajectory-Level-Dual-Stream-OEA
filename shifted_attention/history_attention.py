"""Joint attention over strictly earlier patches of every other sensor.

Public tensors are [batch, sensor, patch, head, head_dim]. Internally token
p*N+i denotes (sensor=i, patch=p). Both backends use a single softmax per
query, accumulate online, and reconstruct probabilities in backward.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _allowed(valid, queries, keys, sensors):
    earlier = queries[:, None] // sensors > keys[None, :] // sensors
    different = queries[:, None] % sensors != keys[None, :] % sensors
    return ((earlier & different)[None, None]
            & valid[:, None, queries, None] & valid[:, None, None, keys])


def _clean_flat(x, valid, dtype):
    return torch.where(valid[:, None, :, None], x.to(dtype), 0.)


class _TorchHistory(torch.autograd.Function):
    """Tiled reference backend. Saves linear-size states even in training."""

    @staticmethod
    def forward(ctx, q, k, v, valid, sensors, tile):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.autocast(q.device.type, enabled=False):
            qf, kf, vf = (_clean_flat(x, valid, dtype) for x in (q, k, v))
            length = q.shape[-2]
            ids = torch.arange(length, device=q.device)
            scale = q.shape[-1] ** -0.5
            output = torch.zeros_like(qf)
            lse = torch.zeros_like(output[..., :1])
            for start in range(0, length, tile):
                stop = min(start + tile, length)
                iq = ids[start:stop]
                num = torch.zeros_like(qf[:, :, start:stop])
                den = torch.zeros_like(num[..., :1])
                maximum = torch.full_like(den, -torch.inf)
                key_stop = ((stop - 1) // sensors) * sensors
                for a in range(0, key_stop, tile):
                    b = min(a + tile, key_stop)
                    ok = _allowed(valid, iq, ids[a:b], sensors)
                    logits = (qf[:, :, start:stop] @ kf[:, :, a:b].transpose(-1, -2)) * scale
                    logits.masked_fill_(~ok, -torch.inf)
                    high = torch.maximum(maximum, logits.amax(-1, keepdim=True))
                    base = torch.where(high.isfinite(), high, 0)
                    old = (maximum - base).exp()
                    weights = (logits - base).exp()
                    den = old * den + weights.sum(-1, keepdim=True)
                    num = old * num + weights @ vf[:, :, a:b]
                    maximum = high
                output[:, :, start:stop] = num / den.clamp_min(1)
                lse[:, :, start:stop] = torch.where(den > 0, maximum + den.clamp_min(1).log(), 0)
        ctx.save_for_backward(q, k, v, valid, output, lse)
        ctx.sensors, ctx.tile = sensors, tile
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, valid, output, lse = ctx.saved_tensors
        length, width = q.shape[-2:]
        sensors, tile = ctx.sensors, ctx.tile
        with torch.autocast(q.device.type, enabled=False):
            qf, kf, vf = (_clean_flat(x, valid, output.dtype) for x in (q, k, v))
            grad = grad_output.to(output.dtype)
            dq, dk, dv = [torch.zeros_like(output) for _ in range(3)]
            correction = (output * grad).sum(-1, keepdim=True)
            ids = torch.arange(length, device=q.device)
            scale = width ** -0.5
            for start in range(0, length, tile):
                stop = min(start + tile, length)
                key_stop = ((stop - 1) // sensors) * sensors
                qr = qf[:, :, start:stop]
                upstream = grad[:, :, start:stop]
                for a in range(0, key_stop, tile):
                    b = min(a + tile, key_stop)
                    key, value = kf[:, :, a:b], vf[:, :, a:b]
                    ok = _allowed(valid, ids[start:stop], ids[a:b], sensors)
                    logits = ((qr @ key.transpose(-1, -2)) * scale).masked_fill(~ok, -torch.inf)
                    prob = (logits - lse[:, :, start:stop]).exp()
                    dlogit = prob * (upstream @ value.transpose(-1, -2) - correction[:, :, start:stop])
                    dq[:, :, start:stop] += (dlogit @ key) * scale
                    dk[:, :, a:b] += (dlogit.transpose(-1, -2) @ qr) * scale
                    dv[:, :, a:b] += prob.transpose(-1, -2) @ upstream
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None


if triton is not None:
    @triton.jit
    def _legal(qids, kids, qvalid, kvalid, N: tl.constexpr):
        return (qvalid[:, None] & kvalid[None, :]
                & (qids[:, None] // N > kids[None, :] // N)
                & (qids[:, None] % N != kids[None, :] % N))

    @triton.jit
    def _history_fwd(Q, K, V, VALID, OUT, LSE, T, N: tl.constexpr, HEADS: tl.constexpr,
                     D: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        start = tl.program_id(0) * BLOCK
        group = tl.program_id(1)
        off = group.to(tl.int64) * T * D
        flags = VALID + (group // HEADS).to(tl.int64) * T
        rows = start + tl.arange(0, BLOCK)
        d = tl.arange(0, D)
        qvalid = tl.load(flags + rows, rows < T, other=0).to(tl.int1)
        q = tl.load(Q + off + rows[:, None] * D + d[None, :], qvalid[:, None], other=0.)
        maximum = tl.full([BLOCK], -float("inf"), tl.float32)
        denom = tl.full([BLOCK], 0., tl.float32)
        acc = tl.full([BLOCK, D], 0., tl.float32)
        key_stop = ((tl.minimum(start + BLOCK, T) - 1) // N) * N
        for a in range(0, tl.cdiv(key_stop, BLOCK)):
            cols = a * BLOCK + tl.arange(0, BLOCK)
            kvalid = tl.load(flags + cols, cols < T, other=0).to(tl.int1)
            ptr = off + cols[:, None] * D + d[None, :]
            k = tl.load(K + ptr, kvalid[:, None], other=0.)
            v = tl.load(V + ptr, kvalid[:, None], other=0.)
            logits = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            ok = _legal(rows, cols, qvalid, kvalid, N)
            logits = tl.where(ok, logits, -float("inf"))
            newmax = tl.maximum(maximum, tl.max(logits, 1))
            base = tl.where(newmax == -float("inf"), 0., newmax)
            factor = tl.exp(maximum - base)
            weight = tl.exp(logits - base[:, None])
            denom = factor * denom + tl.sum(weight, 1)
            acc = factor[:, None] * acc + tl.dot(weight.to(v.dtype), v, input_precision="ieee")
            maximum = newmax
        safe = tl.where(denom > 0., denom, 1.)
        tl.store(OUT + off + rows[:, None] * D + d[None, :], acc / safe[:, None], rows[:, None] < T)
        tl.store(LSE + group.to(tl.int64) * T + rows,
                 tl.where(denom > 0., maximum + tl.log(safe), 0.), rows < T)

    @triton.jit
    def _history_dq(Q, K, V, VALID, LSE, GO, DELTA, DQ, T, N: tl.constexpr, HEADS: tl.constexpr,
                    D: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        start = tl.program_id(0) * BLOCK
        group = tl.program_id(1)
        rowbase = group.to(tl.int64) * T
        flags = VALID + (group // HEADS).to(tl.int64) * T
        rows = start + tl.arange(0, BLOCK)
        d = tl.arange(0, D)
        ptr = (rowbase + rows[:, None]) * D + d[None, :]
        qvalid = tl.load(flags + rows, rows < T, other=0).to(tl.int1)
        q = tl.load(Q + ptr, qvalid[:, None], other=0.)
        grad = tl.load(GO + ptr, qvalid[:, None], other=0.)
        lse = tl.load(LSE + rowbase + rows, rows < T, other=0.)
        delta = tl.load(DELTA + rowbase + rows, rows < T, other=0.)
        acc = tl.full([BLOCK, D], 0., tl.float32)
        key_stop = ((tl.minimum(start + BLOCK, T) - 1) // N) * N
        for a in range(0, tl.cdiv(key_stop, BLOCK)):
            cols = a * BLOCK + tl.arange(0, BLOCK)
            kp = (rowbase + cols[:, None]) * D + d[None, :]
            kvalid = tl.load(flags + cols, cols < T, other=0).to(tl.int1)
            k = tl.load(K + kp, kvalid[:, None], other=0.)
            v = tl.load(V + kp, kvalid[:, None], other=0.)
            logits = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            ok = _legal(rows, cols, qvalid, kvalid, N)
            prob = tl.exp(tl.where(ok, logits - lse[:, None], -float("inf")))
            dp = tl.dot(grad.to(v.dtype), tl.trans(v), input_precision="ieee")
            ds = prob * (dp - delta[:, None])
            acc += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
        tl.store(DQ + ptr, acc * SCALE, rows[:, None] < T)

    @triton.jit
    def _history_dkv(Q, K, V, VALID, LSE, GO, DELTA, DK, DV, T,
                     N: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
                     SCALE: tl.constexpr, BLOCK: tl.constexpr):
        start = tl.program_id(0) * BLOCK
        group = tl.program_id(1)
        rowbase = group.to(tl.int64) * T
        flags = VALID + (group // HEADS).to(tl.int64) * T
        cols = start + tl.arange(0, BLOCK)
        d = tl.arange(0, D)
        kp = (rowbase + cols[:, None]) * D + d[None, :]
        kvalid = tl.load(flags + cols, cols < T, other=0).to(tl.int1)
        k = tl.load(K + kp, kvalid[:, None], other=0.)
        v = tl.load(V + kp, kvalid[:, None], other=0.)
        dk = tl.full([BLOCK, D], 0., tl.float32)
        dv = tl.full([BLOCK, D], 0., tl.float32)
        # No query before the earliest key's next patch can read this tile.
        first = ((start // N + 1) * N) // BLOCK
        for a in range(first, tl.cdiv(T, BLOCK)):
            rows = a * BLOCK + tl.arange(0, BLOCK)
            qp = (rowbase + rows[:, None]) * D + d[None, :]
            qvalid = tl.load(flags + rows, rows < T, other=0).to(tl.int1)
            q = tl.load(Q + qp, qvalid[:, None], other=0.)
            grad = tl.load(GO + qp, qvalid[:, None], other=0.)
            lse = tl.load(LSE + rowbase + rows, rows < T, other=0.)
            delta = tl.load(DELTA + rowbase + rows, rows < T, other=0.)
            logits = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            ok = _legal(rows, cols, qvalid, kvalid, N)
            prob = tl.exp(tl.where(ok, logits - lse[:, None], -float("inf")))
            dp = tl.dot(grad.to(v.dtype), tl.trans(v), input_precision="ieee")
            ds = prob * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds).to(q.dtype), q, input_precision="ieee")
            dv += tl.dot(tl.trans(prob).to(q.dtype), grad.to(q.dtype), input_precision="ieee")
        tl.store(DK + kp, dk * SCALE, cols[:, None] < T)
        tl.store(DV + kp, dv, cols[:, None] < T)


class _TritonHistory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, valid, sensors, tile):
        b, heads, length, d = q.shape
        with torch.cuda.device(q.device):
            output = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty((b, heads, length), dtype=torch.float32, device=q.device)
            grid = (triton.cdiv(length, tile), b * heads)
            _history_fwd[grid](q, k, v, valid, output, lse, length, sensors, heads,
                               d, d ** -0.5, tile, num_warps=4)
        ctx.save_for_backward(q, k, v, valid, output, lse)
        ctx.tile, ctx.sensors = tile, sensors
        return output

    @staticmethod
    def backward(ctx, grad):
        q, k, v, valid, output, lse = ctx.saved_tensors
        b, heads, length, d = q.shape
        with torch.cuda.device(q.device):
            grad = grad.contiguous()
            delta = (grad * output).sum(-1).contiguous()
            dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
            args = (length, ctx.sensors, heads, d, d ** -0.5, ctx.tile)
            grid = (triton.cdiv(length, ctx.tile), b * heads)
            _history_dq[grid](q, k, v, valid, lse, grad, delta, dq, *args, num_warps=4)
            _history_dkv[grid](q, k, v, valid, lse, grad, delta, dk, dv, *args, num_warps=4)
        return dq, dk, dv, None, None, None


class _NoHistory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        return torch.zeros_like(q)

    @staticmethod
    def backward(ctx, grad):
        zero = torch.zeros_like(grad)
        return zero, zero, zero


def historical_attention(q, k, v, valid, *, backend="auto", tile_size=64):
    """Joint exact softmax across individual donor (sensor, patch) pairs.

    Inputs q/k/v have [B,N,P,J,e]; validity is bool [B,N,P].
    Returns [B,N,P,J,e]. For a legal empty set, output and gradients are zero.
    Under CUDA autocast FP32 inputs use mixed precision tensor products with
    FP32 softmax and state. FP64 uses the torch reference for numerical checks.
    """
    if q.ndim != 5 or q.shape != k.shape or q.shape != v.shape or q.shape[:3] != valid.shape:
        raise ValueError("Expected q,k,v [B,N,P,J,e] and valid [B,N,P]")
    if not q.is_floating_point() or q.dtype != k.dtype or q.dtype != v.dtype or valid.dtype != torch.bool:
        raise ValueError("q,k,v must have matching floating dtype and valid must be boolean")
    if q.device != k.device or q.device != v.device or q.device != valid.device:
        raise ValueError("All operands must share a device")
    if tile_size < 1 or backend not in {"triton", "torch", "auto"}:
        raise ValueError("Invalid history backend or tile_size")
    b, sensors, patches, heads, d = q.shape
    if min(q.shape) < 1:
        raise ValueError("All history axes must be nonempty")
    if sensors == 1 or patches == 1:
        return _NoHistory.apply(q, k, v)
    def flatten(x):
        return x.permute(0, 3, 2, 1, 4).reshape(b, heads, patches * sensors, d).contiguous()
    result_dtype = q.dtype
    if q.is_cuda and q.dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        q, k, v = (x.to(dtype) for x in (q, k, v))
    supported = (triton is not None and q.is_cuda and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
                 and d in (16, 32, 64, 128) and tile_size in (16, 32, 64, 128))
    if backend == "triton" and not supported:
        raise RuntimeError("The Triton history backend requires CUDA, Triton, and supported tile/head widths")
    operator = _TritonHistory if supported and backend != "torch" else _TorchHistory
    flat_valid = valid.transpose(1, 2).reshape(b, patches * sensors).contiguous()
    result = operator.apply(flatten(q), flatten(k), flatten(v), flat_valid, sensors, tile_size)
    return result.reshape(b, heads, patches, sensors, d).permute(0, 3, 2, 1, 4).to(result_dtype)
