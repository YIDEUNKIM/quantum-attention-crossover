"""Phase 2-L2: run the gate circuits on the grid of the plan and compare every quantity with the L1 emulator.

For each route, at the same degree: the amplitude of the softmax state, the amplitude and direction of the output, the
success after exact amplification, the oracle uses, and the qubits against src/circuits/qubit_budget.py. An entry above
the tolerance on complex64 is run again on complex128, which separates rounding from an implementation error.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import csv
import itertools
import json
import math
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pennylane as qml
import yaml
from scipy.special import ive, softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/emulator"))
from data import make_row, random_instance  # noqa: E402
from l2_circuits import (  # noqa: E402
    Allocator,
    Prepared,
    amplify,
    amplitude_block,
    apply_values,
    hadamard_square_and_values,
    projected,
    qsvt_state,
    reflection_to,
    row_block,
    simulate,
    taylor_copy,
    theorem_1_output,
)
from polynomials import WindowPolynomial  # noqa: E402
from qubit_budget import budget  # noqa: E402
from routes import COPIES, normalized_output, run_direct, run_window  # noqa: E402

ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS, L1 = ASSUMPTIONS["l2"], ASSUMPTIONS["emulator"]
FIELDS = (
    "route N d k mode seed device t qubits amplification_qubits budget_qubits state_amplitude_l1 state_amplitude_error "
    "output_amplitude_l1 output_amplitude_error direction_error state_rounds output_rounds final_success "
    "final_direction_error uses_A_circuit uses_A_l1 uses_V_circuit uses_V_l1 gates final_status max_error passes "
    "contrast_max_error gate_histogram"
).split()


@dataclass(frozen=True)
class Case:
    """One route at one degree on one instance, with the L1 values that the circuit must reproduce."""

    route: str
    instance: dict
    row: object
    mode: str
    seed: int
    k: int
    scale: float
    y: np.ndarray
    value_alpha: float
    state: np.ndarray  # polynomial at the row values
    record: dict  # L1 record
    coefficients: np.ndarray | None = None  # Chebyshev series for the QSVT routes


def chebyshev_exp_coefficients(a, degree):
    coefficients = 2 * ive(np.arange(degree + 1), a)
    coefficients[0] /= 2
    return coefficients


def row_scales(instance, row, mode, route):
    """Return (scale, y, alpha of V, truth). Route C has the row scale, routes A and B load Q and K directly."""
    sqrt_d = math.sqrt(row.d)
    if route.startswith("C"):
        norm = row.query_norm * row.key_norm_max
        truth, _ = normalized_output(softmax(row.scores / sqrt_d), row.values)
        return norm / sqrt_d, row.scores / norm, float(np.linalg.norm(row.values, axis=1).max()), truth
    alpha0 = float(np.linalg.norm(instance["Q"]) * np.linalg.norm(instance["K"]))
    tau = sqrt_d if mode == "T_classical" else alpha0
    truth, _ = normalized_output(softmax(row.scores / tau), row.values)
    return alpha0 / tau, row.scores / alpha0, float(np.linalg.norm(row.values)), truth


def make_case(route, n, d, k, mode, seed, scale=None):
    instance = random_instance(n, d, SETTINGS["entry_scale"] if scale is None else scale, 0, seed)
    row = make_row(instance, n - 1, False)
    base = "A1" if route == "A1f" else route
    t, y, value_alpha, truth = row_scales(instance, row, mode, route)
    log_alpha_v, exponent = math.log(value_alpha), t / COPIES[base]
    if route == "C_window":
        window, epsilon = L1["window"], SETTINGS["window"]["epsilon"]
        record = run_window(route, y, t, row, log_alpha_v, truth, epsilon, L1)
        degree = int(record["k"])
        polynomial = WindowPolynomial(exponent, float(y.max()), window["cut_times_a"], window["delta_over_epsilon"] * epsilon, window["max_degree"])
        return Case(route, instance, row, mode, seed, degree, t, y, value_alpha, polynomial.values(y, degree), record, polynomial.coefficients[: degree + 1])
    settings = L1 | {"epsilon": [], "max_degree": k}
    record = run_direct(base, y, t, row, log_alpha_v, truth, settings, {k})[0][0]
    if base.startswith("A"):
        state = sum((exponent * y) ** m / math.factorial(m) for m in range(k + 1))
        coefficients = None
    else:
        coefficients = chebyshev_exp_coefficients(exponent, k)
        state = np.polynomial.chebyshev.chebval(y, coefficients)
    return Case(route, instance, row, mode, seed, k, t, y, value_alpha, state, record, coefficients)


def build_state(case, allocator, system):
    query, keys = case.instance["Q"], case.instance["K"]
    n_rows = len(query)
    if case.route in ("A1", "A1f", "A2"):
        alpha_q, alpha_k = np.linalg.norm(query), np.linalg.norm(keys)
        exponent = case.scale / COPIES["A1" if case.route == "A1f" else case.route]
        return taylor_copy(allocator, system, query / alpha_q, keys / alpha_k, n_rows - 1, exponent, case.k)[0]
    if case.route == "B":
        alpha_q, alpha_k = np.linalg.norm(query), np.linalg.norm(keys)
        block, projector = amplitude_block(allocator, system, query / alpha_q, keys / alpha_k, n_rows - 1)
    else:
        block, projector = row_block(allocator, system, query[-1], keys)
    return qsvt_state(allocator, system, block, projector, case.coefficients)


def amplitudes_of(prepared, wire_count, device):
    return projected(simulate(prepared.ops, wire_count, device), wire_count, prepared)


def signed_distance(a, b):
    return float(min(np.linalg.norm(a - b), np.linalg.norm(a + b)))


def histogram(ops):
    return dict(sorted(Counter(op.id if op.id else f"{op.name}/{len(op.wires)}" for op in ops).items()))


def run_case(case, device):
    """Build the route, measure it, and return the comparison fields."""
    n, values = int(math.log2(len(case.row.scores))), case.row.values
    base = "A1" if case.route == "A1f" else case.route
    l1_state, l1_output = 10.0 ** -case.record["log10_state_amp"], 10.0 ** -case.record["log10_output_amp"]
    psi = case.state / np.linalg.norm(case.state)
    direction = normalized_output(psi if COPIES[base] == 1 else psi**2, values)[0]
    fields = {"state_amplitude_l1": l1_state, "output_amplitude_l1": l1_output}

    allocator = Allocator()
    state = build_state(case, allocator, allocator.take(n))
    fields["state_amplitude_error"] = abs(float(np.linalg.norm(amplitudes_of(state, allocator.count, device))) - l1_state)
    amplified, fields["state_rounds"] = amplify(state, l1_state, allocator.take(1)[0])
    amplification_qubits, copy_uses = 2, 0
    if case.route == "A2" or case.route == "B":
        output = apply_values(amplified, allocator, values, case.value_alpha)
    elif case.route == "A1":
        second = build_state(case, allocator, allocator.take(n))
        second, _ = amplify(second, l1_state, allocator.take(1)[0])
        output, amplification_qubits = hadamard_square_and_values(amplified, second, allocator, values, case.value_alpha), 3
    elif case.route == "A1f":  # disjoint ancillas, so one simulated copy gives both copies of the full circuit
        copy_qubits = allocator.count
        psi_circuit = amplitudes_of(amplified, copy_qubits, device).real
        psi_circuit = psi_circuit / np.linalg.norm(psi_circuit)
        copy_uses = sum(op.id == "U_K" for op in amplified.ops)
        allocator = Allocator()
        first_system, second_system = allocator.take(n), allocator.take(n)
        pair = qml.QubitUnitary(reflection_to(np.kron(psi_circuit, psi_circuit)), wires=first_system + second_system, id="psi_pair")
        output = hadamard_square_and_values(Prepared([pair], first_system, []), Prepared([], second_system, []), allocator, values, case.value_alpha)
    else:
        output = theorem_1_output(amplified, allocator, values)
    if len(output.ops) > SETTINGS["max_gates"]:
        return fields | {"final_status": "output_circuit_over_gate_limit", "gates": len(output.ops)}
    amplitudes = amplitudes_of(output, allocator.count, device)[: direction.size]
    measured = float(np.linalg.norm(amplitudes))
    fields["output_amplitude_error"] = abs(measured - l1_output)
    fields["direction_error"] = signed_distance(amplitudes / measured, direction)

    final, fields["output_rounds"] = amplify(output, l1_output, allocator.take(1)[0])
    fields["qubits"] = allocator.count if case.route != "A1f" else max(allocator.count, copy_qubits)
    fields["amplification_qubits"] = amplification_qubits if case.route != "A1f" else 1
    fields["gates"] = len(final.ops)
    fields["uses_A_circuit"] = sum(op.id == "U_K" for op in final.ops) + 2 * copy_uses * sum(op.id == "psi_pair" for op in final.ops)
    fields["uses_V_circuit"] = sum(op.id == "U_V" for op in final.ops)
    fields["gate_histogram"] = json.dumps(histogram(final.ops))
    if len(final.ops) > SETTINGS["max_gates"]:
        return fields | {"final_status": "amplified_circuit_over_gate_limit"}
    amplitudes = amplitudes_of(final, allocator.count, device)
    success = float(np.linalg.norm(amplitudes)) ** 2
    return fields | {
        "final_status": "run", "final_success": success,
        "final_direction_error": signed_distance(amplitudes[: direction.size] / math.sqrt(success), direction),
    }  # fmt: skip


def largest_error(fields):
    errors = [fields.get(key, 0.0) for key in ("state_amplitude_error", "output_amplitude_error", "direction_error", "final_direction_error")]
    if "final_success" in fields:
        errors.append(abs(1 - fields["final_success"]))
    return max(errors)


def evaluate_case(spec):
    """Run one specification on the primary device, and on the contrast device if it misses the tolerance."""
    route, n, d, k, mode, seed, scale = spec
    case = make_case(route, n, d, k, mode, seed, scale)
    primary, contrast = SETTINGS["devices"]["primary"], SETTINGS["devices"]["contrast"]
    fields = run_case(case, primary)
    error = largest_error(fields)
    tolerance = SETTINGS["match_tolerance"]
    budget_route = {"A1f": "A1f", "C_window": "C"}.get(route, route)
    row = {
        "route": route, "N": n, "d": d, "k": case.k, "mode": mode, "seed": seed, "device": "/".join(primary), "t": case.scale,
        "budget_qubits": budget(int(math.log2(n)), int(math.log2(d)), k)[budget_route] if case.k in (1, 3) else "",
        "uses_A_l1": 10.0 ** case.record["log10_uses_A"], "uses_V_l1": 10.0 ** case.record["log10_uses_V"], "max_error": error,
    } | fields  # fmt: skip
    if error > tolerance:
        row["contrast_max_error"] = largest_error(run_case(case, contrast))
    best = min(error, row.get("contrast_max_error", math.inf))
    uses_match = "uses_A_circuit" not in fields or (
        math.isclose(fields["uses_A_circuit"], row["uses_A_l1"], rel_tol=1e-6) and math.isclose(fields["uses_V_circuit"], row["uses_V_l1"], rel_tol=1e-6)
    )
    return row | {"passes": best <= tolerance and uses_match}


def specifications():
    for n, d, k, mode, seed in itertools.product(SETTINGS["N"], SETTINGS["d"], SETTINGS["k"], ("T_classical", "T_paper"), range(SETTINGS["seeds"])):
        routes = ["A1f", "A2", "B"] + (["A1"] if k == 1 else []) + (["C"] if mode == "T_classical" else [])
        for route in routes:
            yield route, n, d, k, mode, seed, None
    window = SETTINGS["window"]
    for seed in range(window["seeds"]):
        yield "C_window", window["N"], window["d"], 0, "T_classical", seed, window["entry_scale"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    specs = list(specifications())
    with open(arguments.output / "l2_comparison.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, extrasaction="ignore")
        writer.writeheader()
        with ProcessPoolExecutor(arguments.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {pool.submit(evaluate_case, spec): spec for spec in specs}
            for number, job in enumerate(as_completed(jobs), 1):
                row = job.result()
                writer.writerow(row)
                file.flush()
                print(number, len(specs), row["route"], row["N"], row["d"], row["k"], row["mode"], row["seed"],
                      f"{row['max_error']:.2e}", row.get("final_status"), row["passes"], flush=True)  # fmt: skip
        gpu = SETTINGS["devices"]["gpu_check"]
        gpu_contrast = [gpu[0], "complex128"]
        tolerance = SETTINGS["match_tolerance"]
        for spec in (spec for spec in specs if spec[5] == 0):  # the same circuits on the GPU, first seed only
            route, n, d, k, mode, seed, scale = spec
            case = make_case(route, n, d, k, mode, seed, scale)
            fields = run_case(case, gpu)
            error = largest_error(fields)
            contrast = largest_error(run_case(case, gpu_contrast)) if error > tolerance else None
            writer.writerow(
                {"route": route, "N": n, "d": d, "k": case.k, "mode": mode, "seed": seed, "device": "/".join(gpu),
                 "t": case.scale, "max_error": error, "contrast_max_error": contrast,
                 "passes": min(error, math.inf if contrast is None else contrast) <= tolerance} | fields
            )  # fmt: skip
            file.flush()
            print("gpu", route, n, d, case.k, mode, f"{error:.2e}", contrast, fields.get("final_status"), flush=True)


if __name__ == "__main__":
    main()
