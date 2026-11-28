"""Cross-sensor history attention numerical and mask contract."""
import pytest
import torch

from shifted_attention.history_attention import historical_attention


def dense(q, k, v, valid):
    batch, sensors, patches, heads, d = q.shape
    def flatten(x):
        return x.permute(0, 3, 2, 1, 4).reshape(batch, heads, patches*sensors, d)
    q, k, v = (flatten(x) for x in (q, k, v))
    ids = torch.arange(sensors*patches, device=q.device)
    mask = (ids[:, None] // sensors > ids[None, :] // sensors) & (ids[:, None] % sensors != ids[None, :] % sensors)
    present = valid.transpose(1, 2).reshape(batch, -1)
    mask = mask[None, None] & present[:, None, None, :] & present[:, None, :, None]
    scores = (q @ k.transpose(-1, -2)) * d**-.5
    scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.where(mask, scores.masked_fill(~mask.any(-1, keepdim=True), 0).softmax(-1), 0)
    return (weights @ v).reshape(batch, heads, patches, sensors, d).permute(0, 3, 2, 1, 4)


@pytest.mark.parametrize("seed", [0, 23])
def test_tiled_joint_softmax_and_backward(seed):
    gen = torch.Generator().manual_seed(seed)
    qkv = [torch.randn(2, 3, 7, 2, 4, dtype=torch.float64, generator=gen, requires_grad=True) for _ in range(3)]
    valid = torch.rand(2, 3, 7, generator=gen) > .25
    valid[0] = False
    grad = torch.randn(*qkv[0].shape, generator=gen, dtype=torch.float64)
    actual = historical_attention(*qkv, valid, backend="torch", tile_size=4)
    expected = dense(*qkv, valid)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-12)
    for got, want in zip(torch.autograd.grad(actual, qkv, grad), torch.autograd.grad(expected, qkv, grad)):
        torch.testing.assert_close(got, want, atol=1e-13, rtol=1e-12)
    assert actual[0].count_nonzero() == 0


@pytest.mark.parametrize("n,p", [(1, 4), (4, 1)])
def test_no_history_retains_zero_gradient(n, p):
    qkv = [torch.randn(2, n, p, 2, 4, requires_grad=True) for _ in range(3)]
    out = historical_attention(*qkv, torch.ones(2,n,p,dtype=torch.bool))
    assert not out.any()
    assert all(not v.any() for v in torch.autograd.grad(out.sum(), qkv))


def test_missing_nan_tokens_do_not_contaminate_valid_donors():
    valid = torch.ones(1, 3, 4, dtype=torch.bool)
    valid[0, 1, 0] = False
    observed = valid[..., None, None]
    clean = [torch.randn(1, 3, 4, 1, 4) for _ in range(3)]
    qs = [x.masked_fill(~observed, float("nan")).requires_grad_() for x in clean]
    got = historical_attention(*qs, valid, tile_size=3)
    expected = dense(*(x.masked_fill(~observed, 0) for x in clean), valid)
    torch.testing.assert_close(got, expected)
    for gradient in torch.autograd.grad(got.sum(), qs):
        assert torch.isfinite(gradient).all()
        assert not gradient[0, 1, 0].any()


def test_two_channels_support_temporal_selection_and_long_lag():
    q = torch.zeros(1, 2, 12, 1, 1, dtype=torch.float64, requires_grad=True)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    k[0, 1, 0] = 4.
    v[0, 1, 0] = 2.
    valid = torch.ones(1, 2, 12, dtype=torch.bool)
    pred = historical_attention(q,k,v,valid,tile_size=3)[0,0,11,0,0]
    torch.testing.assert_close(pred, pred.new_tensor(2/11))
    grad = torch.autograd.grad(pred, q)[0][0,0,11,0,0]
    torch.testing.assert_close(grad, pred.new_tensor(8*10/121))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_forward_and_backward(dtype):
    pytest.importorskip("triton")
    torch.manual_seed(13)
    device = torch.device("cuda")
    qkv = [torch.randn(2, 3, 17, 3, 32, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    valid = torch.rand(2, 3, 17, device=device) > .3
    valid[0, :, :5] = False
    valid[1] = False
    upstream = torch.randn_like(qkv[0])
    actual = historical_attention(*qkv, valid, backend="triton", tile_size=32)
    got = torch.autograd.grad(actual, qkv, upstream)
    # The FP64 oracle avoids matmul TF32 or BF16 differences.
    qkv64 = [x.detach().double().requires_grad_() for x in qkv]
    expected = dense(*qkv64, valid)
    want = torch.autograd.grad(expected, qkv64, upstream.double())
    tol = .035 if dtype == torch.bfloat16 else 5e-5
    for x,y in [(actual,expected), *zip(got,want)]:
        torch.testing.assert_close(x.double(), y, rtol=tol, atol=tol)
    assert actual[1].count_nonzero() == 0
    assert all(g[1].count_nonzero() == 0 for g in got)
