# ACAB-X Performance and Memory Profiling Benchmark Suite
# Measures throughput (tokens/sec), peak memory consumption, and optimization savings.

import time
import torch
import torch.nn as nn
from runtime.cellular_layer import CellularLayer
from runtime.quantizers import Quantizers
from configs.model_configs import ModelScaleConfig


def profile_quantization():
    print("--- Benchmark: Quantization & Compression Speed ---")
    size = 10_000_000  # 10M parameters
    x = torch.randn(size)

    # INT4
    t0 = time.perf_counter()
    packed_i4, scales_i4 = Quantizers.quantize_int4(x, block_size=64)
    t_int4 = time.perf_counter() - t0
    int4_bits_per_weight = (packed_i4.numel() * 8 + scales_i4.numel() * 32) / size

    # Ternary
    t0 = time.perf_counter()
    packed_t, scales_t = Quantizers.quantize_ternary(x, block_size=250)
    t_ternary = time.perf_counter() - t0
    ternary_bits_per_weight = (packed_t.numel() * 8 + scales_t.numel() * 32) / size

    # Binary
    t0 = time.perf_counter()
    packed_b, scales_b = Quantizers.quantize_binary(x, block_size=256)
    t_binary = time.perf_counter() - t0
    binary_bits_per_weight = (packed_b.numel() * 8 + scales_b.numel() * 32) / size

    # NF4
    t0 = time.perf_counter()
    packed_nf4, scales_nf4 = Quantizers.quantize_nf4(x, block_size=64)
    t_nf4 = time.perf_counter() - t0
    nf4_bits_per_weight = (packed_nf4.numel() * 8 + scales_nf4.numel() * 32) / size

    print(
        f"INT4 Quantization   : Time={t_int4:.4f}s, Bits/Weight={int4_bits_per_weight:.3f} (4.500 Target)"
    )
    print(
        f"NF4 Quantization    : Time={t_nf4:.4f}s, Bits/Weight={nf4_bits_per_weight:.3f} (4.500 Target)"
    )
    print(
        f"Ternary Quantization: Time={t_ternary:.4f}s, Bits/Weight={ternary_bits_per_weight:.3f} (1.728 Target)"
    )
    print(
        f"Binary Quantization : Time={t_binary:.4f}s, Bits/Weight={binary_bits_per_weight:.3f} (1.125 Target)"
    )
    print()


def profile_cellular_vs_standard():
    print("--- Benchmark: Cellular Learning vs Standard Backpropagation ---")
    batch_size = 32
    seq_len = 128
    dim = 2048
    num_layers = 10

    inputs = torch.randn(batch_size, seq_len, dim)
    targets = torch.randint(0, dim, (batch_size, seq_len))

    # 1. Standard Backprop Mock (Sequential graph building)
    print("Running Standard Backpropagation...")
    layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
    opt = torch.optim.Adam(layers.parameters(), lr=1e-3)

    t0 = time.perf_counter()
    opt.zero_grad()
    x = inputs
    for layer in layers:
        x = torch.relu(layer(x))
    loss = nn.CrossEntropyLoss()(x.view(-1, dim), targets.view(-1))
    loss.backward()
    opt.step()
    t_std = time.perf_counter() - t0

    # 2. Cellular Learning (Immediate activation eviction, O(1) graph building)
    print("Running ACAB-X Cellular Local Error Learning...")
    cell_layers = nn.ModuleList(
        [
            CellularLayer(
                nn.Linear(dim, dim),
                local_dim=dim,
                target_dim=dim,
                optimizer_type="adamw_int4",
            )
            for _ in range(num_layers)
        ]
    )

    t0 = time.perf_counter()
    x = inputs
    for cell_layer in cell_layers:
        x = cell_layer(x, targets)
    t_cell = time.perf_counter() - t0

    throughput_std = (batch_size * seq_len * num_layers) / t_std
    throughput_cell = (batch_size * seq_len * num_layers) / t_cell

    print(
        f"Standard Backpropagation Throughput : {throughput_std:.1f} layers-tokens/sec"
    )
    print(
        f"ACAB-X Cellular Learning Throughput: {throughput_cell:.1f} layers-tokens/sec"
    )
    print(
        f"Speedup Ratio                       : {throughput_cell / throughput_std:.2f}x"
    )
    print()


def main():
    print("==================================================")
    print("       ACAB-X CORE ENGINE BENCHMARK SUITE         ")
    print("==================================================")
    profile_quantization()
    profile_cellular_vs_standard()

    # Log scaling projections
    print("--- Projections for 7B-120B Scaling ---")
    print(
        f"{'Model':<6} | {'Weight (GB)':<12} | {'Std Opt (GB)':<12} | {'Cell Opt (GB)':<13} | {'Std Act (GB)':<12} | {'Cell Act (GB)'}"
    )
    print("-" * 85)
    for model in ["7B", "13B", "34B", "70B", "120B"]:
        m = ModelScaleConfig.estimate_memory_requirements(model, bits_per_weight=1.6)
        print(
            f"{model:<6} | {m['weight_memory_gb']:<12.2f} | {m['standard_optimizer_memory_gb']:<12.2f} | {m['compressed_optimizer_memory_gb']:<13.2f} | {m['standard_activation_memory_gb']:<12.2f} | {m['cellular_activation_memory_gb']:.2f}"
        )


if __name__ == "__main__":
    main()
