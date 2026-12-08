"""Phase 0 check: GHZ and QFT on lightning.gpu and lightning.qubit for 20 to 30 qubits.

Run with CUDA_VISIBLE_DEVICES set to one physical GPU index. Writes results/phase0_benchmark.csv after every size.
The time per gate subtracts a measurement-only run of the same size. It still contains the QNode overhead, which
matters at the small end of the range. The states are compared by L2 distance, because at 30 qubits single
amplitudes are near 3e-5 and a maximum-amplitude test could not detect a wrong result. GPU memory is polled every
0.1 s, so the peak growth can miss allocations that live only milliseconds at the small end of the range.
"""
import csv
import gc
import importlib.metadata as metadata
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SIZES = range(20, 31)
GPU, CPU = "lightning.gpu", "lightning.qubit"
GPU_REPEATS, CPU_REPEATS_SMALL, CPU_SMALL_MAX = 5, 3, 26
CHUNK = 2**24
BYTES_PER_AMPLITUDE = 8  # complex64
PACKAGES = ("pennylane", "pennylane-lightning-gpu", "custatevec-cu12", "numpy")


def check_memory_rule(n):
    limits = ASSUMPTIONS["memory"]
    gib = 2**n * BYTES_PER_AMPLITUDE / 2**30
    if n > limits["max_qubits"] or gib > limits["max_statevector_gib"]:
        raise SystemExit(f"{n} qubits need {gib} GiB, above the limits in configs/assumptions.yaml")
    return gib


def ghz(n):
    qml.Hadamard(0)
    for wire in range(n - 1):
        qml.CNOT([wire, wire + 1])


def qft(n):
    angles = np.random.default_rng(ASSUMPTIONS["seed"]).uniform(0, np.pi, n)
    for wire, angle in enumerate(angles):
        qml.RY(angle, wire)
    qml.QFT(wires=range(n))


def no_gates(n):
    pass


def qnode(device_name, n, circuit, measurement):
    @qml.qnode(qml.device(device_name, wires=n, c_dtype=np.complex64))
    def run():
        circuit(n)
        return measurement()

    return run


def median_seconds(run, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def expval_z0():
    return qml.expval(qml.Z(0))


def timed(device_name, n, circuit, repeats):
    """Return (seconds, measurement-only seconds, gates, microseconds per gate)."""
    run = qnode(device_name, n, circuit, expval_z0)
    gates = qml.specs(run, level="device")().resources.num_gates
    seconds = median_seconds(run, repeats)
    del run
    gc.collect()  # a device keeps its state vector, so two live devices would need twice the memory
    baseline = median_seconds(qnode(device_name, n, no_gates, expval_z0), repeats)
    gc.collect()
    return seconds, baseline, gates, (seconds - baseline) / gates * 1e6


def state(device_name, n, circuit):
    fetched = np.asarray(qnode(device_name, n, circuit, qml.state)())
    gc.collect()
    return fetched


def compare(a, b):
    """Return the L2 distance, infidelity, and both norm deviations, accumulated in double precision."""
    distance2 = overlap = norm_a = norm_b = 0.0
    for start in range(0, a.size, CHUNK):
        x, y = a[start : start + CHUNK].astype(np.complex128), b[start : start + CHUNK].astype(np.complex128)
        distance2 += float(np.sum(np.abs(x - y) ** 2))
        overlap += np.vdot(x, y)
        norm_a += float(np.sum(np.abs(x) ** 2))
        norm_b += float(np.sum(np.abs(y) ** 2))
    return np.sqrt(distance2), 1 - abs(overlap) ** 2 / (norm_a * norm_b), norm_a - 1, norm_b - 1


def gpu_memory_mib(physical_index):
    query = ["nvidia-smi", f"--id={physical_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True).stdout)


def measure_gpu(physical_index, n, circuit):
    """Time the circuit on the GPU and fetch its state, while tracking the peak memory growth."""
    baseline_mib, peak, stop = gpu_memory_mib(physical_index), [0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_memory_mib(physical_index))
            time.sleep(0.1)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        timing = timed(GPU, n, circuit, GPU_REPEATS)
        fetched = state(GPU, n, circuit)
    finally:
        stop.set()
        watcher.join()
    return timing, fetched, peak[0] - baseline_mib


def main():
    physical_index = int(os.environ["CUDA_VISIBLE_DEVICES"])
    print({package: metadata.version(package) for package in PACKAGES}, flush=True)
    print("cpu_count", os.cpu_count(), "OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS"), flush=True)
    rows = []
    for n in SIZES:
        gib = check_memory_rule(n)
        cpu_repeats = CPU_REPEATS_SMALL if n <= CPU_SMALL_MAX else 1
        for name, circuit in (("GHZ", ghz), ("QFT", qft)):
            (gpu_s, gpu_base, gates, gpu_us), gpu_state, growth = measure_gpu(physical_index, n, circuit)
            cpu_s, cpu_base, _, cpu_us = timed(CPU, n, circuit, cpu_repeats)
            distance, infidelity, gpu_norm, cpu_norm = compare(gpu_state, state(CPU, n, circuit))
            ghz_error = (
                float(max(abs(gpu_state[0] - np.sqrt(0.5)), abs(gpu_state[-1] - np.sqrt(0.5)))) if name == "GHZ" else ""
            )
            rows.append(
                {
                    "qubits": n,
                    "circuit": name,
                    "gates": gates,
                    "statevector_GiB": gib,
                    "gpu_peak_growth_MiB": growth,
                    "gpu_s": gpu_s,
                    "gpu_measure_only_s": gpu_base,
                    "gpu_us_per_gate": gpu_us,
                    "cpu_s": cpu_s,
                    "cpu_measure_only_s": cpu_base,
                    "cpu_us_per_gate": cpu_us,
                    "cpu_over_gpu_per_gate": cpu_us / gpu_us,
                    "l2_distance": distance,
                    "infidelity": infidelity,
                    "gpu_norm2_minus_1": gpu_norm,
                    "cpu_norm2_minus_1": cpu_norm,
                    "ghz_endpoint_error": ghz_error,
                }
            )
            print(rows[-1], flush=True)
            del gpu_state
            gc.collect()
            with open(ROOT / "results/phase0_benchmark.csv", "w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
