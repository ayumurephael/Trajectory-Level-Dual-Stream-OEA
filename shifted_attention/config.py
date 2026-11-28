"""Serializable settings for the eight-layer Trajectory-Level Dual-Stream OEA."""
from dataclasses import dataclass


ARCHITECTURE_ID = "trajectory-level-dual-stream-oea-8x1-v1"


@dataclass(frozen=True)
class ModelConfig:
    architecture_id: str = ARCHITECTURE_ID
    patch_width: int = 8
    stream_width: int = 192
    heads: int = 6
    unique_blocks: int = 8
    loops: int = 1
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
        if self.architecture_id != ARCHITECTURE_ID:
            raise ValueError(f"Unsupported architecture: {self.architecture_id}")
        sizes = (self.patch_width, self.stream_width, self.heads, self.unique_blocks,
                 self.loops, self.root_seeds, self.point_seeds, self.patch_chunk_size,
                 self.source_chunk_size, self.history_tile_size)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("Model dimensions, step counts and tile sizes must be positive integers.")
        if self.unique_blocks != 8 or self.loops != 1:
            raise ValueError("TrajectoryLevelOEA requires eight independent blocks and a single pass.")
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
        return self.unique_blocks

    @classmethod
    def from_checkpoint(cls, config):
        """Require explicit architecture metadata at every checkpoint entry point."""
        if not isinstance(config, dict) or config.get("architecture_id") != ARCHITECTURE_ID:
            found = config.get("architecture_id") if isinstance(config, dict) else None
            raise ValueError(f"Unsupported checkpoint architecture: {found!r}; expected {ARCHITECTURE_ID}")
        if config.get("unique_blocks") != 8 or config.get("loops") != 1:
            raise ValueError("Checkpoint must declare eight independent blocks and a single pass.")
        return cls(**config)
