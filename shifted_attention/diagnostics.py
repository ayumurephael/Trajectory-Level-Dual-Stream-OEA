"""Read-only per-depth trajectory and routing measurements for selected queries."""
import torch

from .model import _reject


def _routes(q, k, valid, batch, sensor, patch):
    """Materialize one query row (heads × sensors × past patches) at a time."""
    heads, dim = q.shape[-2:]
    n = valid.shape[1]
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    legal = valid[batch, :, :patch].clone() & valid[batch, sensor, patch]
    legal[sensor] = False
    token_count = int(legal.sum())
    if token_count:
        queries, keys = q[batch, sensor, patch], k[batch, :, :patch]
        if q.is_cuda and torch.is_autocast_enabled("cuda"):
            mixed = torch.get_autocast_dtype("cuda")
            queries, keys = queries.to(mixed), keys.to(mixed)
        with torch.autocast(q.device.type, enabled=False):
            logits = torch.einsum("hd,nphd->hnp", queries.to(dtype), keys.to(dtype)) * dim**-0.5
            mass = torch.softmax(logits.masked_fill(~legal, -torch.inf).flatten(1), dim=1)
            mass = mass.reshape(heads, n, patch)
    else:
        mass = torch.zeros((heads, n, patch), device=q.device, dtype=dtype)
    return {"legal": legal.cpu(), "legal_tokens": token_count, "legal_channels": int(legal.any(1).sum()),
            "token_mass": mass.cpu(), "channel_mass": mass.sum(-1).cpu(),
            "lag_mass": mass.sum(1).flip(-1).cpu()}


@torch.inference_mode()
def trace_window(model, values, observed, time, channel_valid, queries=(), row_valid=None):
    """Return records at all depths. Each requested (batch,sensor,patch) is zero-based.

    token_mass[h,j,q] gives the individual source token's probability; lag_mass[h,0]
    denotes one patch back. Empty sets have zero mass. Direction cosines compare
    each block to its first-pass context and use NaN for zero-norm trajectories.
    """
    state, valid, pe, _ = model.tokenize(values, observed, time, channel_valid, row_valid)
    queries = list(queries)
    for key in queries:
        if len(key) != 3 or any(type(i) is not int or not 0 <= i < size for i, size in zip(key, valid.shape)):
            raise ValueError("Diagnostic query outside [batch,channel,patch].")
    residual = model.initial_residual(state, valid)
    order, inverse = model._time_order(valid)
    first = {}
    records = []
    for stack_pass in range(model.config.loops):
        for block_id, block in enumerate(model.blocks):
            prev = state
            state, q, k, _, context = block.update_state(state, valid, pe, order, inverse)
            before = residual.unflatten(-1, context.shape[-2:]).square().sum((2, 4))
            residual = _reject(residual, context, model.config.projection_epsilon)
            after = residual.unflatten(-1, context.shape[-2:]).square().sum((2, 4))
            if stack_pass == 0:
                first[block_id] = context
            baseline = first[block_id]
            norm = torch.sqrt(baseline.square().sum((2, 4)) * context.square().sum((2, 4)))
            dot = (context * baseline).sum((2, 4))
            cosine = torch.where(norm > 0, dot / norm.clamp_min(torch.finfo(norm.dtype).tiny), torch.nan)
            roots, root_valid = model.root_head(state, residual, valid)
            records.append({"step":len(records)+1, "stack_pass":stack_pass, "block":block_id,
                            "root_logits":roots.cpu(), "root_valid":root_valid.cpu(),
                            "state_delta_norm":torch.linalg.vector_norm(state-prev, dim=(2,3)).cpu(),
                            "residual_energy":after.cpu(), "energy_removed":(before-after).cpu(),
                            "first_pass_context_cosine":cosine.cpu(),
                            "routes":{key:_routes(q,k,valid,*key) for key in queries}})
    return records
