[BUG] Operator hash ignores most of a large array, so an execution cache can return another circuit's result
---
Expected behavior
---
Two gates with different matrices have different hashes, as the docstring of the `hash` property says ("uniquely represents the operator"). An execution cache returns a stored result only for the same circuit.
---
Actual behavior
---
The operator hash uses `_process_data`, which is built from `str([... d ...])`, and numpy abbreviates arrays above its print threshold of 1000 elements. Two `QubitUnitary` gates on 5 or more wires with the same first and last three rows and columns therefore have the same hash, although `qml.equal` says they differ. `QuantumScript.hash` inherits this, and the execution cache looks up results by that hash, so it can return the result of the other circuit without any error.
---
Additional information
---
I ran this on 0.45.1. On main at 7627efc the path looks the same (`_process_data` in `core/operator/base.py`, `hash` in `core/qscript.py`, `workflow/_cache_transform.py`), but I only read that code and did not run it. On main, `Operator.hash` is deprecated in favor of `hash(op)` (#9488), but `__hash__` still uses `_process_data`, so the path above does not change.

I checked `default.qubit` and `lightning.qubit`. Both are wrong in one batch with `cache=True` and with a cache dict shared between executions, including a `QNode` given a shared dict. These are correct: a `QNode` with default settings, `cache=True` across two calls (a new cache per batch), and `max_diff=2` across two calls.

Generic random matrices do not collide, because their corners differ. Matrices with structure do, such as controlled or zero-padded matrices and their adjoints, which are common in block encodings and QSVT.

Computing the hash inside `with np.printoptions(threshold=sys.maxsize):` makes the hashes differ, which I checked. A hash of the array bytes may be cheaper, but I did not test it.

In lightning.gpu 0.45.0 the same collision also made the gate cache apply the wrong matrix. pennylane-lightning main no longer looks these matrices up in the cache (#1416), so I am not reporting that part.

I searched the existing issues and did not find a report of this.

Assisted-by: Claude Code
---
Source code
---
import numpy as np
import pennylane as qml

rng = np.random.default_rng(0)
u = np.eye(32)
u[3:-3, 3:-3] = np.linalg.qr(rng.standard_normal((26, 26)))[0]

layer = [qml.RY(0.3 + 0.2 * wire, wires=wire) for wire in range(5)]
gates = [qml.QubitUnitary(m, wires=range(5)) for m in (u, u.T)]
tapes = [qml.tape.QuantumScript(layer + [gate], [qml.state()]) for gate in gates]

print("matrices differ by", np.linalg.norm(u - u.T), "qml.equal:", qml.equal(*gates))
print("same gate hash:", hash(gates[0]) == hash(gates[1]), "same tape hash:", tapes[0].hash == tapes[1].hash)

device = qml.device("default.qubit", wires=5)
correct = qml.execute(tapes[1:], device, cache=False)[0]
print("one batch with cache=True:", np.linalg.norm(qml.execute(tapes, device, cache=True)[1] - correct))
cache = {}
qml.execute(tapes[:1], device, cache=cache)
print("a shared cache dict:", np.linalg.norm(qml.execute(tapes[1:], device, cache=cache)[0] - correct))

# Output:
# matrices differ by 7.318595501417699 qml.equal: False
# same gate hash: True same tape hash: True
# one batch with cache=True: 0.5001742843769365
# a shared cache dict: 0.5001742843769365
---
System information
---
Name: pennylane
Version: 0.45.1
Platform info:           Linux-7.0.0-30-generic-x86_64-with-glibc2.39
Python version:          3.12.3
Numpy version:           2.5.4
Scipy version:           1.18.1
JAX version:             None
Catalyst version:        None
Installed devices:
- lightning.qubit (pennylane_lightning-0.45.0)
- default.clifford (pennylane-0.45.1)
- default.gaussian (pennylane-0.45.1)
- default.mixed (pennylane-0.45.1)
- default.qubit (pennylane-0.45.1)
- default.qutrit (pennylane-0.45.1)
- default.qutrit.mixed (pennylane-0.45.1)
- default.tensor (pennylane-0.45.1)
- null.qubit (pennylane-0.45.1)
- reference.qubit (pennylane-0.45.1)
- lightning.gpu (pennylane_lightning_gpu-0.45.0)
