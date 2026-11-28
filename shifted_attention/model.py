"""Looped trajectory-level OEA for end-to-end window RCA and pointwise TSAD."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import MultiHeadAttention, StateLinear, accumulation_dtype, masked_rows
from .config import ModelConfig
from .history_attention import historical_attention


class CorrectedProjection(nn.Module):
    """An affine map with a zero-initialized nonlinear correction."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = StateLinear(in_features, out_features)
        self.correction = StateLinear(out_features, out_features)

    def forward(self, x):
        return self.skip(x) + self.correction(F.gelu(self.hidden(x)))


def feed_forward(width):
    return nn.Sequential(StateLinear(width, 4 * width), nn.GELU(), StateLinear(4 * width, width))


def _prefix_patch_medians(difference, endpoints):
    """Median finite gap in every prefix ending at endpoints (exclusive).

    Sort values once; select the two middle order statistics for every prefix
    together. At each rank bit, stable-partition the sequence and map every
    query interval into its selected half (a wavelet-matrix range quantile).
    Work O(B (T+P) log T), memory O(B (T+P)), no host synchronization.
    """
    batch, length = difference.shape
    sorted_gaps, permutation = difference.sort(dim=1)
    ranks = torch.empty_like(permutation)
    ticks = torch.arange(length, device=difference.device).expand(batch, -1)
    ranks.scatter_(1, permutation, ticks)
    count = torch.isfinite(difference).long().cumsum(1).index_select(1, endpoints - 1)
    wanted = torch.stack(((count-1).clamp_min(0)//2, count//2), dim=-1).flatten(1)
    right = endpoints.repeat_interleave(2).expand(batch, -1)
    left = torch.zeros_like(right)
    answer = torch.zeros_like(wanted)
    for bit in reversed(range((length - 1).bit_length())):
        zero = ((ranks >> bit) & 1) == 0
        prefix = F.pad(zero.long().cumsum(1), (1, 0))
        zero_left = prefix.gather(1, left)
        zero_right = prefix.gather(1, right)
        n_zero = zero_right - zero_left
        n_total_zero = prefix[:, -1:]
        choose_one = wanted >= n_zero
        answer = answer + (choose_one.long() << bit)
        wanted = torch.where(choose_one, wanted - n_zero, wanted)
        left = torch.where(choose_one, n_total_zero + left - zero_left, zero_left)
        right = torch.where(choose_one, n_total_zero + right - zero_right, zero_right)
        if bit:
            before = prefix[:, :-1]
            location = torch.where(zero, before, n_total_zero + ticks - before)
            reordered = torch.empty_like(ranks)
            reordered.scatter_(1, location, ranks)
            ranks = reordered
    middle = sorted_gaps.gather(1, answer).reshape(batch, -1, 2)
    return torch.where(count > 0, middle.mean(-1), 1.0)


@torch.no_grad()
def patch_positions(clock, rows, patch_width, width):
    """Physical-clock sinusoid from real rows and positive adjacent prefix gaps."""
    clock = clock.double()
    first_valid = rows.long().argmax(1, keepdim=True)
    origin = torch.where(rows.any(1, keepdim=True), clock.gather(1, first_valid), 0.)
    relative = torch.where(rows, clock - origin, 0.)
    gaps = clock[:, 1:] - clock[:, :-1]
    usable = rows[:, 1:] & rows[:, :-1] & (gaps > 0)
    difference = F.pad(torch.where(usable, gaps, torch.inf), (1, 0), value=torch.inf)
    endpoints = torch.arange(patch_width, rows.shape[1] + 1, patch_width, device=clock.device)
    unit = _prefix_patch_medians(difference, endpoints)
    count = rows.unflatten(1, (-1, patch_width)).sum(-1).clamp_min(1)
    positions = relative.unflatten(1, (-1, patch_width)).sum(-1) / count / (unit * patch_width)
    frequencies = torch.arange(0, width, 2, dtype=torch.float64, device=clock.device)
    phase = positions[..., None] * torch.exp(frequencies * (-math.log(10000.) / width))
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)


class TemporalAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query = StateLinear(dim, dim)
        self.key = StateLinear(dim, dim)
        self.value = StateLinear(dim, dim)
        self.output = StateLinear(dim, dim)

    def forward(self, y, pe, order, inverse):
        # Pack valid tokens first in chronological order. Thus causal SDPA never
        # sees padding for a valid query, even with channels missing interior
        # patches. Unpacking + the caller's target mask discard padded outputs.
        width = y.shape[-1]
        index = order[..., None].expand(-1, -1, -1, width)
        positioned = (y + pe[:, None]).gather(2, index)
        packed = y.gather(2, index)
        def heads(x):
            return x.flatten(0, 1).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q = heads(self.query(positioned))
        k = heads(self.key(positioned))
        v = heads(self.value(packed))
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        combined = context.transpose(1, 2).reshape_as(y)
        result = self.output(combined)
        return result.gather(2, inverse[..., None].expand_as(result))


def _reject(residual, context, epsilon):
    e = residual.unflatten(-1, context.shape[-2:])
    # Inputs are already zero at masked query rows. Axes 2,4 are P and d_head.
    numerator = (e * context).sum((2, 4), keepdim=True)
    denominator = context.square().sum((2, 4), keepdim=True) + epsilon
    return (e - (numerator / denominator) * context).flatten(-2)


class TrajectoryBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        width = cfg.stream_width
        self.time_norm = nn.LayerNorm(width)
        self.temporal = TemporalAttention(width, cfg.heads)
        self.cross_norm = nn.LayerNorm(width)
        self.query = StateLinear(width, width, bias=False)
        self.key = StateLinear(width, width, bias=False)
        self.value = StateLinear(width, width, bias=False)
        self.output = StateLinear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = feed_forward(width)

    def history(self, q, k, v, valid):
        c = historical_attention(q, k, v, valid, backend=self.config.history_backend,
                                 tile_size=self.config.history_tile_size)
        return c.to(accumulation_dtype(v))

    def update_state(self, state, valid, pe, order, inverse):
        z = masked_rows(state + self.temporal(self.time_norm(state), pe, order, inverse), valid)
        normalized = self.cross_norm(z)
        shape = (self.config.heads, -1)
        q = self.query(normalized).unflatten(-1, shape)
        k = self.key(normalized).unflatten(-1, shape)
        v = self.value(z).unflatten(-1, shape).to(accumulation_dtype(state))
        context = self.history(q, k, v, valid)
        dot = (v * context).sum(-1, keepdim=True)
        weight = dot / (context.square().sum(-1, keepdim=True) + self.config.projection_epsilon)
        hidden = masked_rows(z + self.output((weight * context).flatten(-2)), valid)
        state = masked_rows(hidden + self.ff(self.ff_norm(hidden)), valid)
        return state, q, k, v, context

    def forward(self, state, residual, valid, pe, order, inverse):
        state, _, _, _, context = self.update_state(state, valid, pe, order, inverse)
        return state, _reject(residual, context, self.config.projection_epsilon)


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class LoopedTrajectoryOEA(nn.Module):
    """Four independently parameterized blocks, revisited in order on each loop."""
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        width, dim, w = cfg.stream_width, cfg.final_width, cfg.patch_width
        self.tokenizer = CorrectedProjection(3*w, width)
        self.blocks = nn.ModuleList(TrajectoryBlock(cfg) for _ in range(cfg.unique_blocks))
        self.root_pool = SeedPool(dim, cfg.heads, cfg.root_seeds, cfg.source_chunk_size)
        self.root_compress = CorrectedProjection(cfg.root_seeds * dim, dim)
        self.root_score = nn.Sequential(nn.LayerNorm(dim), StateLinear(dim, 1))
        self.unpatch = StateLinear(width, w * dim)
        self.point_pool = SeedPool(dim, cfg.heads, cfg.point_seeds, cfg.source_chunk_size)
        self.point_compress = CorrectedProjection(cfg.point_seeds * dim, dim)
        self.point_score = nn.Sequential(nn.LayerNorm(dim), StateLinear(dim, 1))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, CorrectedProjection):
                nn.init.zeros_(module.correction.weight)
                nn.init.zeros_(module.correction.bias)

    def decay_parameter_groups(self, weight_decay):
        affine = {id(m.weight) for m in self.modules() if isinstance(m, nn.Linear)}
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) in affine],
             "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in affine],
             "weight_decay": 0.},
        ]

    def tokenize(self, values, observed, time, channel_valid, row_valid=None):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed [batch,time,channel].")
        batch, length, sensors = values.shape
        if time.shape != (batch, length) or channel_valid.shape != (batch, sensors):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones_like(time, dtype=torch.bool)
        if row_valid.shape != time.shape:
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-length) % w
        rows = F.pad(row_valid.bool(), (0, pad))
        observed = observed.bool() & channel_valid[:, None].bool() & row_valid[..., None].bool()
        clean = torch.where(observed, values, 0.)
        x = F.pad(clean.transpose(1, 2), (0, pad)).unflatten(-1, (-1, w))
        obs_pad = F.pad(observed.transpose(1, 2), (0, pad))
        obs = obs_pad.unflatten(-1, (-1, w))
        valid = obs.any(dim=-1)
        row = rows.unflatten(-1, (-1, w))[:, None].expand_as(obs)
        state = masked_rows(self.tokenizer(torch.cat((x, obs.to(x.dtype), row.to(x.dtype)), -1)), valid)
        pe = patch_positions(F.pad(time, (0, pad)), rows, w, self.config.stream_width).to(state.dtype)
        return state, valid, pe, obs_pad

    def initial_residual(self, state, valid):
        dim = state.shape[-1]
        num = torch.linalg.vector_norm(state, dim=(2, 3), keepdim=True)
        size = valid.sum(2, keepdim=True).unsqueeze(-1).clamp_min(1) * dim
        rms = num / size.to(num.dtype).sqrt()
        return state / (rms + self.config.trajectory_rms_epsilon)

    def _run(self, enabled, fn, *args):
        if enabled and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    @staticmethod
    def _time_order(valid):
        # Absolute indices break ties so both permutations are deterministic.
        p = torch.arange(valid.shape[-1], device=valid.device)
        order = torch.where(valid, p, p + valid.shape[-1]).argsort(-1)
        return order, order.argsort(-1)

    def encode(self, state, valid, pe):
        residual = self.initial_residual(state, valid)
        order, inverse = self._time_order(valid)
        for _ in range(self.config.loops):
            for block in self.blocks:
                state, residual = self._run(self.config.checkpoint_blocks, block,
                                            state, residual, valid, pe, order, inverse)
        return state, residual

    def root_head(self, state, residual, valid):
        batch, sensors, patches = valid.shape
        memory = torch.cat((state, residual), dim=-1)
        pooled = self.root_pool(memory.flatten(0, 1), valid.flatten(0, 1))
        summary = self.root_compress(pooled.reshape(batch, sensors, -1))
        logits = self.root_score(summary).squeeze(-1)
        present = valid.any(-1)
        return torch.where(present, logits, 0.), present

    def _point_chunk(self, state, observed):
        batch, sensors, patches, _ = state.shape
        dim, w = self.config.final_width, self.config.patch_width
        points = self.unpatch(state).reshape(batch, sensors, patches*w, dim)
        features = points.transpose(1, 2).reshape(-1, sensors, dim)
        valid = observed.transpose(1, 2).reshape(-1, sensors)
        pooled = self.point_pool(features, valid)
        score = self.point_score(self.point_compress(pooled.flatten(1))).reshape(batch, -1)
        return torch.where(observed.any(1), score, 0.)

    def point_head(self, state, observed_pad, length):
        w, chunk = self.config.patch_width, self.config.patch_chunk_size
        outputs = []
        for start in range(0, state.shape[2], chunk):
            stop = min(start + chunk, state.shape[2])
            outputs.append(self._run(self.config.checkpoint_decoder, self._point_chunk,
                                     state[:, :, start:stop], observed_pad[:, :, start*w:stop*w]))
        return torch.cat(outputs, dim=-1)[:, :length], observed_pad.any(1)[:, :length]

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None):
        if reconstruction_mask is not None:
            raise ValueError("Trajectory OEA trains with terminal RCA and TSAD supervision.")
        state, valid, pe, obs_pad = self.tokenize(values, observed, time, channel_valid, row_valid)
        state, residual = self.encode(state, valid, pe)
        roots, root_valid = self.root_head(state, residual, valid)
        points, point_valid = self.point_head(state, obs_pad, values.shape[1])
        return {"root_logits": roots, "root_valid": root_valid,
                "anomaly_logits": points, "anomaly_valid": point_valid}

    @torch.no_grad()
    def replay_window(self, values, observed, time, channel_valid, row_valid=None):
        """Frozen E-only counterfactuals; equivalent to three runs with identical H.

        Each independent block defines its own first-pass C and routing (Q,K).
        Later passes reuse those block-specific tensors on the indicated E path.
        This stores linear-size Q/K/C, never the full joint attention probabilities.
        """
        state, valid, pe, obs_pad = self.tokenize(values, observed, time, channel_valid, row_valid)
        live = self.initial_residual(state, valid)
        first_context = first_route = live
        order, inverse = self._time_order(valid)
        cache = []
        eps = self.config.projection_epsilon
        for loop_index in range(self.config.loops):
            for block_id, block in enumerate(self.blocks):
                state, q, k, v, c = block.update_state(state, valid, pe, order, inverse)
                live = _reject(live, c, eps)
                if loop_index == 0:
                    cache.append((q, k, c))
                    first_context = first_route = live
                else:
                    q0, k0, c0 = cache[block_id]
                    first_context = _reject(first_context, c0, eps)
                    first_route = _reject(first_route, block.history(q0, k0, v, valid), eps)
        point, point_valid = self.point_head(state, obs_pad, values.shape[1])
        results = {}
        for name, residual in (("dynamic", live), ("first_context", first_context),
                               ("first_routing", first_route)):
            root, root_valid = self.root_head(state, residual, valid)
            results[name] = {"root_logits": root, "root_valid": root_valid,
                             "anomaly_logits": point, "anomaly_valid": point_valid}
        return results


# Existing project trainers and inference adapters import this construction name.
ShiftedAttentionModel = LoopedTrajectoryOEA
