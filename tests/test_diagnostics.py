import torch

from shifted_attention.config import ModelConfig
from shifted_attention.diagnostics import trace_window
from shifted_attention.model import TrajectoryLevelOEA


def test_depth_diagnostics_preserve_predictions_and_joint_token_mass():
    torch.manual_seed(9)
    model = TrajectoryLevelOEA(ModelConfig(stream_width=12, patch_width=2)).double().eval()
    x = torch.randn(1, 7, 3, dtype=torch.float64)
    seen = torch.ones_like(x, dtype=torch.bool)
    seen[:, 2:4, 2] = False
    args = x, seen, torch.arange(7).double()[None], torch.ones(1, 3, dtype=torch.bool)
    rows = trace_window(model, *args, queries=[(0, 0, 2), (0, 1, 0)])
    assert [r["block"] for r in rows] == list(range(8))
    assert [r["step"] for r in rows] == list(range(1, 9))
    for previous, current in zip(rows, rows[1:]):
        torch.testing.assert_close(previous["residual_energy"] - current["energy_removed"],
                                   current["residual_energy"])
    torch.testing.assert_close(rows[-1]["root_logits"], model(*args)["root_logits"])
    for row in rows:
        assert (row["energy_removed"] >= -1e-10).all()
        route = row["routes"][0, 0, 2]
        assert route["legal_tokens"] == 3 and route["legal_channels"] == 2
        assert not route["token_mass"][:, ~route["legal"]].any()
        torch.testing.assert_close(route["channel_mass"].sum(1), torch.ones(6, dtype=x.dtype))
        torch.testing.assert_close(route["lag_mass"], route["token_mass"].sum(1).flip(-1))
        assert row["routes"][0, 1, 0]["legal_tokens"] == 0
