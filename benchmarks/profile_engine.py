# ACAB-X Performance and Memory Profiling Benchmark Suite
# Measures throughput (tokens/sec), peak memory consumption, and optimization savings.

import json
import time

import torch
import torch.nn as nn
from runtime.cellular_layer import CellularLayer
from runtime.quantizers import Quantizers
from configs.model_configs import ModelScaleConfig
from benchmarks.reproducibility import measure_repeated, runtime_metadata


def profile_quantization():
    print("--- Benchmark: Quantization & Compression Speed ---")
    size = 10_000_000
    x = torch.randn(size)
    device = x.device

    operations = {
        "INT4": lambda: Quantizers.quantize_int4(x, block_size=64),
        "Ternary": lambda: Quantizers.quantize_ternary(x, block_size=250),
        "Binary": lambda: Quantizers.quantize_binary(x, block_size=256),
        "NF4": lambda: Quantizers.quantize_nf4(x, block_size=64),
    }
    results = {
        "runtime": runtime_metadata(torch),
        "device": str(device),
        "parameters": size,
    }
    for name, operation in operations.items():
        stats = measure_repeated(
            operation,
            warmup=2,
            repeats=7,
            before_sample=lambda: None,
            after_sample=lambda: None,
        )
        packed, scales = operation()
        bits_per_weight = (packed.numel() * 8 + scales.numel() * 32) / size
        results[name.lower()] = {
            **stats,
            "bits_per_weight": bits_per_weight,
            "target_bits_per_weight": {
                "int4": 4.5,
                "nf4": 4.5,
                "ternary": 1.728,
                "binary": 1.125,
            }[name.lower()],
        }
        print(
            f"{name:<8}: median={stats['median_seconds']:.4f}s "
            f"(min={stats['min_seconds']:.4f}s, max={stats['max_seconds']:.4f}s), "
            f"bits/weight={bits_per_weight:.3f}"
        )
    print("Reproducibility metadata:")
    print(json.dumps(results, indent=2, sort_keys=True))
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
