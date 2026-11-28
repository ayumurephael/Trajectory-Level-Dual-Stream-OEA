from dataclasses import asdict

import pytest
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.model import TrajectoryLevelOEA, _prefix_patch_medians, patch_positions


@pytest.fixture(autouse=True)
def single_thread():
    # Small fixtures do not benefit from multithreaded CPU scheduling.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny(**kw):
    return TrajectoryLevelOEA(ModelConfig(**dict({"stream_width": 12, "patch_width": 2,
                                                    "checkpoint_blocks": False,
                                                    "checkpoint_decoder": False}, **kw)))


def inputs():
    torch.manual_seed(284)
    values = torch.randn(2, 11, 3, dtype=torch.float64)
    observed = torch.ones_like(values, dtype=torch.bool)
    observed[0, 2:4, 1] = False
    observed[0, 4, :] = False
    observed[1] = False
    times = torch.tensor([4,6,8,10,14,16,20,27,31,39,76], dtype=torch.float64).expand(2, -1)
    channels = torch.tensor([[True, True, True], [True, False, True]])
    rows = torch.ones_like(times, dtype=torch.bool)
    rows[:, 5] = False
    values.masked_fill_(~observed, torch.nan)
    return values, observed, times, channels, rows


def assert_same(left, right):
    assert left.keys() == right.keys()
    for name in left:
        torch.testing.assert_close(left[name], right[name], atol=1e-10, rtol=1e-10)


def test_clock_median_exact_prefix_with_duplicates_and_missing_gaps():
    gen = torch.Generator().manual_seed(74)
    for t in [1, 2, 9, 16, 37, 80]:
        gaps = torch.randint(1, 15, (4, t), generator=gen).double()
        gaps[torch.rand(4, t, generator=gen) < .4] = torch.inf
        ends = torch.arange(1,t+1)
        expected = torch.ones_like(gaps)
        for i in range(4):
            for end in ends.tolist():
                valid = gaps[i,:end]
                valid = valid[torch.isfinite(valid)]
                if valid.numel():
                    expected[i,end-1] = torch.quantile(valid, .5)
        torch.testing.assert_close(_prefix_patch_medians(gaps, ends), expected)
    rows = torch.tensor([[False, True, True, True, False, True]])
    clock = torch.tensor([[float("nan"), 9, 11, 21, float("nan"),40]], dtype=torch.float64)
    result = patch_positions(clock + 1e10, rows, 2, 12)
    # Prefix at 2nd patch has median of 2 and 10 (=6), and mean relative time 7.
    torch.testing.assert_close(result[0,1,0], torch.sin(torch.tensor(7./12.,dtype=torch.float64)))


def test_eight_independent_blocks_order_and_parameter_accounting():
    production = TrajectoryLevelOEA()
    assert sum(p.numel() for p in production.parameters()) == 11_002_946
    assert len(production.blocks) == production.config.depth == 8
    # Each parameter has its own storage, including equivalent projections at distinct depths.
    parameters = [param for block in production.blocks for param in block.parameters()]
    assert len({p.untyped_storage().data_ptr() for p in parameters}) == len(parameters)
    model = tiny().double()
    called = []
    handles = [b.register_forward_hook(lambda _, args, result, i=i: called.append(i))
               for i,b in enumerate(model.blocks)]
    model(*inputs())
    for handle in handles:
        handle.remove()
    assert called == list(range(8))


def test_heads_masks_permutation_and_reload():
    torch.manual_seed(11)
    model = tiny().double().eval()
    x, measured, clock, channels, rows = inputs()
    dynamic = model(x, measured, clock, channels, rows)
    assert dynamic["root_logits"].shape == (2,3) and dynamic["anomaly_logits"].shape == (2,11)
    assert not dynamic["root_valid"][1].any()
    assert not dynamic["anomaly_valid"][0,4] and not dynamic["anomaly_valid"][0,5]
    assert not dynamic["root_logits"][1].any() and not dynamic["anomaly_logits"][1].any()
    perm = [2,0,1]
    changed = model(x[:,:,perm], measured[:,:,perm],clock, channels[:,perm], rows)
    for name in dynamic:
        expected = dynamic[name][:,perm] if name.startswith("root_") else dynamic[name]
        torch.testing.assert_close(expected, changed[name], atol=1e-10,rtol=1e-10)
    restored = ModelConfig.from_checkpoint(asdict(model.config))
    loaded = TrajectoryLevelOEA(restored).double().eval()
    loaded.load_state_dict(model.state_dict(), strict=True)
    assert_same(dynamic, loaded(x, measured, clock, channels, rows))


def test_all_eight_layers_backpropagate_and_checkpointing_preserves_gradients():
    torch.manual_seed(94)
    rematerialized = tiny(checkpoint_blocks=True, checkpoint_decoder=True).double().train()
    direct = tiny().double().train()
    direct.load_state_dict(rematerialized.state_dict())
    def calc(model):
        result = model(*inputs())
        (result["root_logits"].square().sum()+result["anomaly_logits"].square().sum()).backward()
        return result
    assert_same(calc(direct), calc(rematerialized))
    expected = dict(direct.named_parameters())
    for name, param in rematerialized.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        torch.testing.assert_close(param.grad, expected[name].grad, atol=1e-9, rtol=1e-9)
    for block in direct.blocks:
        assert block.query.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("override", [
    {"architecture_id": "looped-trajectory-level-oea-4x2-v1", "unique_blocks": 4, "loops": 2},
    {"unique_blocks": 4, "loops": 2},
    {"unique_blocks": 8, "loops": 2},
])
def test_main_rejects_foreign_architectures(override):
    cfg = asdict(ModelConfig())
    with pytest.raises(ValueError):
        ModelConfig.from_checkpoint(dict(cfg, **override))
    with pytest.raises(ValueError):
        ModelConfig(**dict(cfg, **override))
    del cfg["architecture_id"]
    with pytest.raises(ValueError, match="checkpoint architecture"):
        ModelConfig.from_checkpoint(cfg)


def test_single_sensor_and_missing_patches_causal_prefix():
    torch.manual_seed(189)
    model = tiny().double()
    x, mask, clk, channels, rows = inputs()
    z, ok, pe, _ = model.tokenize(x[:,:,:1], mask[:,:,:1], clk,channels[:,:1],rows)
    _, e = model.encode(z, ok, pe)
    torch.testing.assert_close(e, model.initial_residual(z, ok))
    x2, clk2 = x.clone(), clk.clone()
    x2[:,8:] += 200
    clk2[:,8:] += 500
    def states(values, clock):
        z,ok,pe,_ = model.tokenize(values, mask, clock,channels, rows)
        return model.encode(z,ok,pe)
    h0,_=states(x,clk)
    h1,_=states(x2,clk2)
    torch.testing.assert_close(h0[:,:,:4],h1[:,:,:4], atol=1e-10, rtol=1e-10)


def test_temporal_compaction_matches_masked_dense_attention():
    model = tiny().double()
    m = model.blocks[0].temporal
    x, mask, clock, channels, rows = inputs()
    z, ok, pe, _ = model.tokenize(x, mask, clock, channels, rows)
    y = model.blocks[0].time_norm(z)
    order, inverse = model._time_order(ok)
    packed = m(y, pe, order, inverse)
    def split(value):
        return value.unflatten(-1,(6,2)).transpose(2,3)
    q = split(m.query(y+pe[:,None]))
    k = split(m.key(y+pe[:,None]))
    v = split(m.value(y))
    length = ok.shape[-1]
    causal = torch.ones(length,length,dtype=torch.bool).tril()
    allowed = ok[:,:,None,None,:] & causal
    dense = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
    expected = m.output(dense.transpose(2,3).reshape_as(y))
    torch.testing.assert_close(packed[ok],expected[ok],atol=1e-10,rtol=1e-10)
