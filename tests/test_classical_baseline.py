"""The timed kernels must compute the attention of the plan, softmax(Q K^T / sqrt(d)) V."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classical_baseline import (  # noqa: E402
    DTYPES,
    KERNELS,
    complexity,
    decode,
    estimated_gib,
    exact,
    fit_line,
    relative_error,
)

N, D = 256, 64
# Allowed relative error per row. Measured rounding is below 1 eps for BF16 at any tested N and grows with N for FP32,
# see results/classical_baseline_accuracy.csv. Both limits are far below the error of a wrong temperature or mask.
TOLERANCE = {"bfloat16": 2 * torch.finfo(torch.bfloat16).eps, "float32": 1e-4}


def tensors(dtype_name, *rows):
    torch.manual_seed(0)
    return [torch.randn(1, 1, r, D, dtype=DTYPES[dtype_name], device="cuda") for r in rows]


@pytest.mark.parametrize("dtype, backend", KERNELS)
@pytest.mark.parametrize("causal", [False, True])
def test_prefill_matches_formula(dtype, backend, causal):
    query, keys, values = tensors(dtype, N, N, N)
    with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
        output = F.scaled_dot_product_attention(query, keys, values, is_causal=causal)
    assert relative_error(output, exact(query, keys, values, causal)) < TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", TOLERANCE)
def test_tolerance_detects_a_wrong_temperature_and_a_wrong_mask(dtype):
    query, keys, values = tensors(dtype, N, N, N)
    output = F.scaled_dot_product_attention(query, keys, values)
    assert relative_error(output, exact(query, keys * math.sqrt(D), values)) > 10 * TOLERANCE[dtype]
    assert relative_error(output, exact(query, keys, values, causal=True)) > 10 * TOLERANCE[dtype]


@pytest.mark.parametrize("dtype, backend", KERNELS)
def test_decode_appends_to_cache_and_matches_formula(dtype, backend):
    query, keys, values, new_key, new_value = tensors(dtype, 1, N, N, 1, 1)
    with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
        output = decode(query, keys, values, new_key, new_value)
    assert torch.equal(keys[..., -1:, :], new_key) and torch.equal(values[..., -1:, :], new_value)
    assert relative_error(output, exact(query, keys, values)) < TOLERANCE[dtype]


@pytest.mark.parametrize("dtype, backend", [kernel for kernel in KERNELS if kernel[1] != "MATH"])
@pytest.mark.parametrize("causal", [False, True])
def test_prefill_rows_match_formula_at_large_size(dtype, backend, causal):
    size = 2**17
    query, keys, values = tensors(dtype, size, size, size)
    rows = torch.linspace(0, size - 1, 16).long()
    with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
        output = F.scaled_dot_product_attention(query, keys, values, is_causal=causal)
    reference = exact(query, keys, values, causal, rows)
    assert relative_error(output[..., rows.to(output.device), :], reference) < TOLERANCE[dtype]


@pytest.mark.parametrize("dtype, backend", KERNELS)
def test_decode_matches_formula_at_large_size(dtype, backend):
    query, keys, values, new_key, new_value = tensors(dtype, 1, 2**20, 2**20, 1, 1)
    with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
        output = decode(query, keys, values, new_key, new_value)
    assert relative_error(output, exact(query, keys, values)) < TOLERANCE[dtype]


def test_fp32_has_no_flash_kernel():
    query, keys, values = tensors("float32", N, N, N)
    with pytest.raises(RuntimeError, match="No available kernel"), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        F.scaled_dot_product_attention(query, keys, values)


def test_fit_recovers_known_line_across_scales():
    x = complexity("S1_full", 2.0 ** np.arange(7, 18), 64)
    a, b = fit_line(x, 3e-13 * x + 2e-5)
    assert a == pytest.approx(3e-13) and b == pytest.approx(2e-5)


def test_memory_estimate_matches_measured_math_peaks():
    measured_mib = {
        ("S1_causal", 2**15, torch.bfloat16): 13408,
        ("S1_full", 2**15, torch.float32): 9288,
        ("S2", 2**17, torch.bfloat16): 264.6,
    }
    for (scenario, size, dtype), peak in measured_mib.items():
        assert estimated_gib(scenario, "MATH", size, 128, dtype) * 1024 == pytest.approx(peak, rel=0.05)
