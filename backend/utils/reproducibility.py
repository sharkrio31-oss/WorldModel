"""Reproducibility and device selection utilities."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(prefer_cuda: bool = True) -> torch.device:
    """Select CUDA device if available and preferred, else reliably fall back to CPU."""
    if prefer_cuda and torch.cuda.is_available():
        try:
            # Quick sanity allocation to verify the CUDA runtime works on this GPU.
            probe = torch.zeros(1, device="cuda")
            _ = probe.item()
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def collect_environment_info(device: torch.device) -> dict[str, Any]:
    """Capture runtime hardware and software metadata for experiment logs."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": str(device),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_mb"] = round(props.total_memory / (1024 * 1024), 1)
    return info
