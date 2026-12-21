"""ResNet-18 / ResNet-50 workload definitions for controlled CUDA memory benchmarks."""

import torch
import torch.nn as nn
import torchvision.models as tv_models


def build_resnet(
    arch: str = "resnet18",
    num_classes: int = 1000,
    device: str = "cuda",
) -> nn.Module:
    arch_l = arch.lower()
    if arch_l == "resnet18":
        model = tv_models.resnet18(weights=None, num_classes=num_classes)
    elif arch_l == "resnet50":
        model = tv_models.resnet50(weights=None, num_classes=num_classes)
    elif arch_l == "vit_b_16":
        model = tv_models.vit_b_16(weights=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported vision architecture: {arch!r} (choose 'resnet18', 'resnet50', or 'vit_b_16')")
    return model.to(device)


def make_synthetic_vision_batch(
    batch_size: int,
    image_size: int = 224,
    num_classes: int = 1000,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    images = torch.randn((batch_size, 3, image_size, image_size), generator=gen, dtype=torch.float32)
    targets = torch.randint(0, num_classes, (batch_size,), generator=gen, dtype=torch.long)
    return images.to(device), targets.to(device)
