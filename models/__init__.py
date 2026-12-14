"""PyTorch AI workload models for gpu_aware testing and benchmarking."""

from .resnet import build_resnet, make_synthetic_vision_batch
from .transformer import SmallTransformerLM, build_transformer, make_synthetic_sequence_batch

__all__ = [
    "build_resnet",
    "make_synthetic_vision_batch",
    "SmallTransformerLM",
    "build_transformer",
    "make_synthetic_sequence_batch",
]
