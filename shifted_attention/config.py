"""Serializable shape, unrolling and execution settings for trajectory OEA."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    architecture_id: str = "looped-trajectory-level-oea-4x2-v1"
    patch_width: int = 8
    stream_width: int = 192
    heads: int = 6
    unique_blocks: int = 4
    loops: int = 2
    root_seeds: int = 4
    point_seeds: int = 2
    patch_chunk_size: int = 8
    source_chunk_size: int = 128
    history_backend: str = "auto"
    history_tile_size: int = 64
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = True
    projection_epsilon: float = 1e-6
    trajectory_rms_epsilon: float = 1e-6

    def __post_init__(self):
        if self.architecture_id != "looped-trajectory-level-oea-4x2-v1":
            raise ValueError(f"Unsupported architecture: {self.architecture_id}")
        sizes = (self.patch_width, self.stream_width, self.heads, self.unique_blocks,
                 self.loops, self.root_seeds, self.point_seeds, self.patch_chunk_size,
                 self.source_chunk_size, self.history_tile_size)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("Model dimensions, step counts and tile sizes must be positive integers.")
        if self.stream_width % self.heads or self.stream_width % 2:
            raise ValueError("The stream width must be even and divisible by the number of heads.")
        if self.history_backend not in ("auto", "torch", "triton"):
            raise ValueError(f"Unknown history backend: {self.history_backend}")
        if self.projection_epsilon <= 0 or self.trajectory_rms_epsilon <= 0:
            raise ValueError("Positive damping is required.")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @property
    def depth(self):
        return self.unique_blocks * self.loops
