"""Forward GEMM accounting for the Looped Trajectory-Level OEA training ledger."""


def forward_flops(cfg, batch, rows, channels):
    """Logical full-support forward FLOPs at padded batch shapes (two per MAC).

    Counts legal causal edges at full observation; padding, masking, redundant
    tiles, elementwise OEA geometry, and rematerialization affect actual work.
    """
    d = cfg.stream_width
    f = cfg.final_width
    w = cfg.patch_width
    p = (rows + w - 1) // w
    tokens = batch * channels * p

    def corrected(a, b):
        return 2 * (2 * a * b + b * b)

    def pool(seeds, length):
        projections = 4 * (seeds + length) * f * f
        attention = 4 * seeds * length * f
        ffn = 16 * seeds * f * f
        return projections + attention + ffn

    temporal_pairs = batch * channels * p * (p + 1) // 2
    history_pairs = batch * channels * (channels - 1) * p * (p - 1) // 2
    one_execution = 32 * tokens * d * d + 4 * d * (temporal_pairs + history_pairs)
    encoder = cfg.unique_blocks * cfg.loops * one_execution
    tokenizer = tokens * corrected(3 * w, d)
    root = batch * channels * (pool(cfg.root_seeds, p) + corrected(cfg.root_seeds * f, f) + 2 * f)
    point = 2 * tokens * d * w * f + batch * p * w * (
        pool(cfg.point_seeds, channels) + corrected(cfg.point_seeds * f, f) + 2 * f
    )
    return dict(tokenizer=tokenizer, encoder=encoder, root_readout=root, point_readout=point,
                total=tokenizer + encoder + root + point)
