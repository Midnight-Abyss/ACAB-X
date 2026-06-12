# ACAB-X Context Window Scaling & RoPE Interpolation
# Provides NTK-aware positional scaling configuration for long-context training.

import math

# pyrefly: ignore [missing-import]
import torch
from typing import Dict, Any


class RoPEScaler:
    """
    Implements Rotary Position Embedding (RoPE) scaling configurations
    (Linear, Dynamic NTK, and YaRN) to extend model context windows.
    """

    @staticmethod
    def linear_scale(position_ids: torch.Tensor, scale_factor: float) -> torch.Tensor:
        """Simple linear position interpolation (e.g. to double context window)."""
        return position_ids / scale_factor

    @staticmethod
    def get_dynamic_ntk_alpha(
        scale_factor: float, dim: int = 128, base: float = 10000.0
    ) -> float:
        """
        Calculates NTK-aware alpha scaling parameter to stretch position frequencies.
        Prevents fine-grained detail loss in high frequencies.
        """
        # Dynamic NTK-aware RoPE interpolation formula
        alpha = (scale_factor * (dim / 16.0) - 1.0) / (dim / 16.0 - 1.0)
        return float(base * (alpha ** (dim / (dim - 2))))

    @staticmethod
    def configure_attention(
        seq_len: int, max_position_embeddings: int = 4096
    ) -> Dict[str, Any]:
        """
        Recommends context scaling configuration based on target sequence length.
        """
        if seq_len <= max_position_embeddings:
            return {
                "scaling_type": "none",
                "scale_factor": 1.0,
                "attention_mechanism": "standard_flash",
            }

        scale_factor = float(seq_len) / max_position_embeddings

        # Select scaling strategy based on scaling factor
        if scale_factor <= 4.0:
            scaling_type = "linear"
            attention_mechanism = "flash_attention_v2"
        else:
            scaling_type = "dynamic_ntk"
            attention_mechanism = "block_sparse_attention"

        return {
            "scaling_type": scaling_type,
            "scale_factor": scale_factor,
            "attention_mechanism": attention_mechanism,
            "max_position_embeddings": seq_len,
        }
