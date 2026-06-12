# ACAB-X Modular Model Configurations (7B to 120B+ Parameters)
# Maps layer configurations, activation shapes, and memory estimates.

from typing import Dict, Any

MODEL_CONFIGS = {
    "7B": {
        "num_layers": 32,
        "hidden_dim": 4096,
        "intermediate_dim": 11008,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab_size": 32000,
        "param_count": 6.7e9,
    },
    "13B": {
        "num_layers": 40,
        "hidden_dim": 5120,
        "intermediate_dim": 13824,
        "num_attention_heads": 40,
        "num_key_value_heads": 40,
        "vocab_size": 32000,
        "param_count": 13.0e9,
    },
    "34B": {
        "num_layers": 48,
        "hidden_dim": 8192,
        "intermediate_dim": 22016,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
        "param_count": 33.8e9,
    },
    "70B": {
        "num_layers": 80,
        "hidden_dim": 8192,
        "intermediate_dim": 28672,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
        "param_count": 69.8e9,
    },
    "120B": {
        "num_layers": 100,
        "hidden_dim": 10240,
        "intermediate_dim": 36864,
        "num_attention_heads": 80,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
        "param_count": 120.2e9,
    },
}


class ModelScaleConfig:
    @staticmethod
    def get_config(size: str) -> Dict[str, Any]:
        if size not in MODEL_CONFIGS:
            raise ValueError(
                f"Unknown size configuration: {size}. Available sizes: {list(MODEL_CONFIGS.keys())}"
            )
        return MODEL_CONFIGS[size]

    @staticmethod
    def estimate_memory_requirements(
        size: str, bits_per_weight: float = 1.6
    ) -> Dict[str, float]:
        """
        Estimates memory footprints for weights, activations, and optimizer states.
        Returns values in Gigabytes (GB).
        """
        config = ModelScaleConfig.get_config(size)
        params = config["param_count"]

        # 1. Weights: Parameter count * bits per weight / 8 / 1e9 (to convert to GB)
        weight_mem_gb = (params * bits_per_weight) / 8.0 / 1e9

        # 2. Optimizer States (using our compressed 4-bit optimizers vs 32-bit standard)
        # Standard AdamW: 2 states (momentum + variance) * 4 bytes = 8 bytes per parameter (64 bits)
        # Compressed INT4 AdamW: 2 states * 0.5 bytes = 1.0 byte per parameter (8 bits)
        opt_mem_std_gb = (params * 8.0) / 1e9
        opt_mem_compressed_gb = (params * 1.0) / 1e9

        # 3. Activations (Constant memory O(1) depth due to Cellular Layer eviction)
        # Standard Backpropagation scales linearly with layer count
        # Cellular: only stores activations of 1 layer at any time during local update
        single_layer_activations_gb = (
            config["hidden_dim"] * 4096 * 4
        ) / 1e9  # assume batch_size*seq_len = 4096, fp32
        standard_act_mem_gb = single_layer_activations_gb * config["num_layers"]
        cellular_act_mem_gb = single_layer_activations_gb  # Constant O(1)

        return {
            "weight_memory_gb": weight_mem_gb,
            "standard_optimizer_memory_gb": opt_mem_std_gb,
            "compressed_optimizer_memory_gb": opt_mem_compressed_gb,
            "standard_activation_memory_gb": standard_act_mem_gb,
            "cellular_activation_memory_gb": cellular_act_mem_gb,
        }
