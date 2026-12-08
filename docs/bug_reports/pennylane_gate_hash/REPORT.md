# PennyLane와 lightning.gpu의 게이트 해시 결함 보고

작성일은 2026-11-04이다. 양자 attention 실험의 Phase 2-L2 교차 확인에서 발견했으며, 그 실험과 독립적으로 인용할 수 있도록 이 폴더 안에서 재현과 근거를 완결한다.

## 1. 요약

`lightning.gpu` 0.45.0은 dense 게이트의 행렬을 `(이름, 파라미터)` 키로 캐시한다. 이 키가 행렬을 유일하게 식별하지 못해 서로 다른 게이트에 앞선 게이트의 행렬을 경고 없이 다시 적용한다. 오류 메시지가 없고 상태벡터의 노름도 유지되므로 결과만 보아서는 알 수 없다. 키가 겹치는 경로는 세 가지이다(M1~M3). 이와 별도로 근본 원인 중 하나인 연산자 해시의 충돌은 장치와 무관한 실행 캐시에서도 다른 회로의 결과를 돌려준다(M4).

| 번호 | 조건 | 장치 | 정밀도 | 크기 | 측정 오차(L2) | 개발 브랜치 상태 |
|---|---|---|---|---|---|---|
| M1 | `qml.adjoint(QubitUnitary)`, 서로 다른 행렬 2개 이상 | lightning.gpu | 모두 | 무관 (1~3큐비트 확인) | 1.21~1.78 | 수정됨 (PR #1416) |
| M2 | 앞뒤 3행과 3열이 같은 큰 배열 | lightning.gpu | 모두 | 원소 1000개 초과 | 0.29~1.47 | 게이트 캐시는 수정됨, 해시 충돌은 남음 |
| M3 | 해시가 같은 float32로 반올림되는 두 게이트 | lightning.gpu | complex64만 | 무관 (1큐비트 확인) | 0.27~1.98 | 수정됨 (PR #1416) |
| M4 | M2와 같은 행렬, 사용자 캐시 또는 한 배치의 `cache=True` | 모든 장치 (default.qubit, lightning.qubit 확인) | 모두 | 원소 1000개 초과 | 0.50~0.65 | 남음, 보고 대상 |

측정은 측정 시점의 최신 릴리스인 PennyLane 0.45.1과 pennylane-lightning-gpu 0.45.0에서 했다. M1은 역회로를 `qml.adjoint`로 쓰는 일반적인 코드에서 1큐비트로도 재현된다. 개발 브랜치의 상태는 코드와 변경 이력을 읽어 판단한 것이고 실행하지는 않았다(8절).

## 2. 원인

### 2.1 캐시 키 (0.45.0)

- `pennylane_lightning/lightning_gpu/_state_vector.py:53`: `gate_cache_needs_hash`에 BlockEncode, ControlledQubitUnitary, DiagonalQubitUnitary, MultiControlledX, OrbitalRotation, PSWAP, QubitUnitary가 있다.
- 같은 파일 377행: 이 클래스이면 `param = [[r_dtype(operation.hash)]]`이고, 아니면 `param = []`이다. `r_dtype`은 complex64에서 `np.float32`, complex128에서 `np.float64`이다.
- C++의 `StateVectorCudaManaged::applyOperation`: 빈 파라미터는 `{0.0}`이 되고, `gateExists(opName, par[0])`가 참이면 전달된 행렬을 무시하고 캐시된 행렬을 쓴다.

### 2.2 세 경로

- **M1, 빈 파라미터.** `qml.adjoint(op)`는 `AdjointOperation`이고 이 클래스는 `gate_cache_needs_hash`에 없다. 319행에서 이름은 기본 게이트의 `QubitUnitary`로 잡히므로 키가 `("QubitUnitary", 0.0)`으로 고정된다. 따라서 같은 장치에서 처음 나온 adjoint 행렬이 이후의 모든 adjoint에 쓰인다.
- **M2, 잘린 문자열.** `pennylane/operation.py:802`의 `hash`는 387행의 `str([... d ...])`를 쓴다. numpy는 원소가 `threshold`(기본 1000)를 넘는 배열을 앞뒤 3개씩만 출력하므로 나머지 원소는 해시에 반영되지 않는다. docstring은 "uniquely represents the operator"라고 적지만 그렇지 않다.
- **M3, 부동소수 반올림.** 64비트 정수 해시를 float32(가수 24비트)로 바꾸면 서로 다른 해시가 같은 키가 된다. Python의 문자열 해시는 프로세스마다 달라지므로 어떤 쌍이 충돌하는지도 실행마다 달라진다. 재현이 어려운 형태의 오류이다.

### 2.3 실행 캐시 (M4)

`pennylane/tape/qscript.py:151`의 `QuantumScript.hash`는 각 연산의 해시로 만들어지고, `pennylane/workflow/_cache_transform.py:44, 55, 60`은 이 값으로 결과를 찾는다. 따라서 M2의 충돌이 장치와 무관하게 다른 회로의 결과를 돌려준다. `qml.equal`은 두 게이트를 다르다고 판정하므로 라이브러리 안에서도 두 판단이 어긋난다.

### 2.4 개발 브랜치와 이력

- **기본 브랜치는 두 저장소 모두 `main`이다.** `master`도 남아 있으나 Lightning의 `master`(274fd42)는 2026-03-16에 멈춰 있어 근거로 쓰면 안 된다. 이 보고서의 초기 판단도 이것 때문에 틀릴 뻔했다.
- **Lightning `main`(4e0cc76, 2026-10-27):** PR #1416(2026-10-06, 0.46.0-dev)의 변경 이력은 "A matrix passed with an operation is now applied directly instead of being looked up in the gate cache by name"이라고 적는다. C++ 코드도 `if (!gate_matrix.empty())`이면 바로 적용하고 돌아간다. 이 분기에서는 키를 쓰지 않으므로 M1, M2, M3 모두 lightning.gpu에서는 사라지는 것으로 읽힌다. 다만 변경 이력이 적은 증상은 `PauliRot`의 adjoint와 adjoint-Jacobian이고, M2와 M3는 언급되지 않는다. 0.46.0은 아직 출시되지 않았으므로 현재 릴리스 사용자는 영향을 받는다.
- **PennyLane `main`(7627efc, 2026-11-04):** `pennylane/core/operator/base.py:201`의 `_process_data`가 여전히 `str([...])`이고, `pennylane/core/qscript.py:192`의 `hash`가 `hash(op)`로 만들어지며, `_cache_transform.py`가 `tape.hash`를 쓴다. `Operator.hash` 속성은 deprecated되어 `hash(op)`로 바뀌었으나 내용은 같다. 따라서 M4는 남아 있는 것으로 읽힌다.
- **반복되는 결함:** 0.35.0의 PR #579는 "gate cache failed to distinguish between certain gates"를 고치며 해시 키를 도입했다. 그 해시가 M2와 M3의 원인이 되었고, PR #1416이 캐시 자체를 건너뛰어 해결했다. 같은 부류의 조용한 오류가 두 번 수정된 셈이다.

## 3. 측정 결과

재현은 `scope_experiments.py`이고 원자료는 `scope_results.json`이다(`PYTHONHASHSEED=0`). 기준은 `lightning.qubit`의 complex128 상태와의 L2 거리이다. 입력은 RY 층으로 모든 기저에 퍼뜨렸다. 환경은 RTX 5080, 드라이버 595.84, custatevec-cu12 1.15.0, numpy 2.5.4이다.

### 3.1 M2, 크기 경계

앞뒤 3행과 3열이 항등인 무작위 직교 행렬 U와 Uᵀ를 연달아 적용했다.

| 큐비트 | 원소 수 | ‖U − Uᵀ‖ | 해시 동일 | 거리, complex128 | 거리, complex64 |
|---|---|---|---|---|---|
| 4 | 256 | 4.34 | 아니오 | 4e-17 | 7e-8 |
| 5 | 1024 | 7.50 | 예 | 0.603 | 0.603 |
| 6 | 4096 | 11.0 | 예 | 0.823 | 0.823 |
| 7 | 16384 | 15.7 | 예 | 1.069 | 1.069 |
| 8 | 65536 | 22.6 | 예 | 1.184 | 1.184 |

경계는 numpy의 출력 한계와 정확히 일치한다. 앞뒤가 같지 않은 일반 무작위 행렬은 큰 크기에서도 충돌하지 않았다(6큐비트, 거리 4e-16). 따라서 제어 게이트, 영으로 채운 패딩, 그 adjoint처럼 구조가 있는 행렬이 위험하다. 블록 인코딩과 QSVT 회로가 정확히 이런 행렬을 쓴다.

| 클래스 | 해시 동일 | 거리 |
|---|---|---|
| DiagonalQubitUnitary, 11큐비트 | 예 | 1.466 |
| BlockEncode, 32×32 블록 | 예 | 0.285 |
| ControlledQubitUnitary, 표적 5큐비트 | 예 | 3e-17 (별도 경로로 처리되어 틀리지 않음) |

### 3.2 M1, adjoint

| 조건 | 거리 |
|---|---|
| 서로 다른 adjoint 2개, 1, 2, 3큐비트 | 1.213, 1.394, 1.419 |
| 1큐비트, 2개, complex64와 complex128 | 1.776, 1.776 |
| `qml.adjoint(함수)`를 QNode 안에서 사용 | 1.776 |
| 같은 장치의 두 번째 회로 | 1.776 |
| adjoint 1개만 | 0 |
| 같은 행렬의 adjoint 2개 | 3e-17 |
| adjoint 뒤에 일반 QubitUnitary | 0 |

### 3.3 M3, float32 반올림

무작위 1큐비트 회전 200,000개의 해시에서 float32 키가 같고 해시가 다른 쌍이 411개 나왔다. 쌍당 확률은 2.06e-8이고, 서로 다른 게이트 n개에서의 기대 충돌 수는 n = 100에서 1.0e-4, n = 1,000에서 0.010, n = 10,000에서 1.03이다. 찾아낸 쌍 하나는 complex64에서 거리 1.706, complex128에서 6e-17이었다. complex128의 float64 반올림은 무차별 탐색으로 찾기에는 확률이 너무 작아 측정하지 않았다.

### 3.4 지속성

캐시는 장치의 상태벡터에 속한다. 같은 장치에서 U 다음 Uᵀ 회로를 실행하면 두 번째 회로가 첫 번째 회로와 정확히 같은 결과를 냈고(차이 0, 올바른 결과와의 거리 0.654), 새 장치에서는 올바른 결과를 냈다(9e-17).

### 3.5 M4, 실행 캐시

| 조건 (default.qubit) | 거리 |
|---|---|
| 한 배치, `cache=True` | 0.652 |
| 사용자 캐시 사전을 두 호출이 공유, `qml.execute`와 QNode 모두 | 0.652 |
| lightning.qubit, 사용자 캐시 사전 | 0.652 |
| QNode 기본 설정, 호출 2회 | 0 |
| QNode `cache=True`, 호출 2회 (배치마다 새 캐시) | 0 |
| QNode `max_diff=2`, 호출 2회 | 0 |

기본 설정은 안전하다. 사용자 캐시를 공유하거나 충돌하는 회로를 한 배치에 넣을 때만 발생한다.

### 3.6 틀리지 않은 경우

이름 있는 파라미터 게이트 26종(거리 최대 4e-16), `qml.pow`, `qml.exp`, `SpecialUnitary`와 그 adjoint, `qml.prod`, `qml.ctrl`과 그 adjoint, DiagonalQubitUnitary와 BlockEncode의 adjoint는 소규모 시험에서 정확했다. 이들이 왜 안전한지 경로별로 분석하지는 않았다. `lightning.kokkos`는 설치되어 있지 않아 시험하지 않았다.

## 4. 우회와 수정

- **M2의 우회**: `with np.printoptions(threshold=sys.maxsize):` 안에서 실행하면 해시가 모든 원소를 반영한다(거리 0.715에서 9e-17로). `src/circuits/l2_circuits.py`의 `simulate`가 이 방식을 쓴다.
- **M1의 우회**: `qml.adjoint` 대신 `qml.QubitUnitary(U.conj().T, wires)`처럼 명시적인 행렬을 쓴다.
- **M3의 우회**: complex128을 쓴다. 측정 범위에서 재현되지 않았으나 원리적으로 0은 아니다.
- **M4의 우회**: 큰 행렬이 있는 회로에는 사용자 캐시를 공유하지 않고 `cache=False`를 쓴다.
- **lightning.gpu 수정**: 행렬이 함께 전달되면 캐시를 거치지 않고 바로 적용한다. PR #1416이 C++에서 이렇게 고쳤다. 0.45.0에서도 `"Matrix"` 분기로 직접 호출하면 같은 효과임을 `proposed_fix_check.py`로 확인했다(거리 1e-7 이하, `proposed_fix_output.txt`). PR #1416의 코드 자체를 실행한 것은 아니다.
- **PennyLane 수정안**: `_process_data`가 배열 전체를 반영하게 한다. 전체 출력으로 해시가 달라짐은 확인했다. 바이트 기반 해시는 미시험이다.

## 5. 이 프로젝트에 미친 영향

영향이 없음을 다음과 같이 확인했다. `simulate`의 우회를 넣기 전과 후의 GPU 교차 확인이 이 결함을 직접 보여 준다(우회 전 65건 중 38건 실패, 오차 최대 1.4, 우회 후 65건 모두 통과).

- **Phase 2-L2의 CPU 결과**: lightning.qubit에는 이 캐시가 없다.
- **Phase 0 벤치마크**: GHZ와 QFT는 dense 게이트를 쓰지 않는다.
- **Phase 1**: PyTorch만 쓴다.
- **M1**: 회로 코드의 `dagger`는 `qml.adjoint`가 아니라 명시적 행렬을 만든다.
- **M3**: GPU 교차 확인 65건이 complex64에서 CPU와 일치했으므로 이 실행에서는 발생하지 않았다. 다만 우회가 M3를 막아 주지는 않는다.

프로젝트는 0.45.0에 고정되어 있으므로 우회를 유지한다. 0.46.0 이상으로 올리면 재현 코드를 다시 돌려 제거 여부를 정한다.

## 6. 발견 경위

방법론을 쓸 때 쓰일 수 있으므로 틀린 가설도 남긴다.

1. Phase 2-L2의 계획은 CPU complex64로 전체를 돌리고 일부를 GPU로 교차 확인하는 것이었다. Phase 0의 GPU/CPU 일치는 GHZ와 QFT에서만 확인한 상태였다.
2. CPU 198건은 통과했으나 GPU 65건 중 38건이 실패했다. N = 8에서만, 경로 C를 제외하고 실패했다.
3. 첫 가설은 `U_V` 게이트였다. 하지만 어긋남은 그 전에 이미 나타났다.
4. 둘째 가설은 큐비트 순서나 연속 게이트였다. 무작위 직교 행렬로 시험하니 모두 일치해 기각했다.
5. 앞부분을 잘라 가며 첫 어긋남을 찾았다. 실제 회로의 게이트로 후보를 비교하니 GPU는 U†가 아니라 U를 적용하고 있었다(거리 8e-17). 코드에서 해시 캐시를 찾았고 해시 동일을 확인했다.
6. 범위 측정에서 M1과 M3를 추가로 찾았다.
7. 보고 준비 중 기본 브랜치가 `main`임을 알았고, Lightning 쪽이 이미 수정되었음을 확인해 해당 이슈 초안을 폐기했다.

범위 측정에서 저지른 실험 오류도 기록한다. 항등 모서리 행렬은 |0⟩을 바꾸지 않으므로 처음에는 지속성과 실행 캐시 실험이 무조건 거리 0을 냈다. QNode 안에서 만든 게이트를 `qml.apply`로 다시 넣어 RY를 두 번 적용했고, 이 때문에 기본 설정의 QNode가 틀린 것처럼 보였다. numpy 직접 계산과 비교해 기각했다. 또한 `tapes[0][-1]`이 게이트가 아니라 측정이어서 `qml.equal`이 잘못 참으로 나왔다. 교훈은 무작위 입력의 대조군과 독립적인 정답을 두고, 보고 전에 기본 브랜치를 확인해야 한다는 것이다.

## 7. 재현

```
CUDA_VISIBLE_DEVICES=0 python reproduce.py                          # 네 경로의 최소 재현
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python scope_experiments.py # 3절의 측정
CUDA_VISIBLE_DEVICES=0 python proposed_fix_check.py                 # 4절의 "Matrix" 분기 확인
```

`reproduce_output.txt`는 해시 시드 3가지의 출력이다. M1, M2, M4는 시드와 무관하게 같은 값이고, M3는 시드마다 다른 쌍이 충돌한다(거리 0.27, 1.98, 1.39). 패키지 버전은 프로젝트의 `requirements.lock`이 고정한다.

## 8. 외부 보고

PennyLane 생태계의 AI 정책(`AI_Policy.md`)은 사람의 승인 없는 에이전트 활동을 금지하고, 도구로 만든 이슈를 사람이 읽고 검토한 뒤 `Assisted-by`로 표시하도록 요구한다. 이 호스트에는 GitHub 인증 수단도 없다. 따라서 초안만 준비하고 게시는 PI가 한다.

| 저장소 | 대상 | 상태 | URL |
|---|---|---|---|
| PennyLaneAI/pennylane-lightning | M1, M2, M3 | 보고하지 않음. PR #1416으로 `main`에서 해결되어 중복이다 | |
| PennyLaneAI/pennylane | M4와 해시 충돌 | 초안 `github_issue_pennylane.md`, PI 검토 대기, 링크는 `issue_link.txt` | |

**미검증 사항:** `main`에서는 코드를 읽기만 했다. 임시 환경에 PennyLane `main`을 설치해 실행하려 했으나 이 세션의 권한 정책이 외부 코드 실행을 막았다. 출시된 0.45.1에서 측정한 결과이며, 이슈에도 그렇게 적었다.

## 9. 별도 논문을 위한 메모

아직 논문 수준의 결과는 아니며, 현재 가진 것은 네 경로의 원인과 소규모 측정이다. 주장할 수 있는 범위는 "출시된 0.45에서 이 조건으로 재현되고 원인이 이 코드"까지이다. M1의 존재는 이미 업스트림이 알고 고쳤으므로 **새로운 발견으로 주장할 수 없다.** 새로운 부분이 될 수 있는 것은 M2와 M3의 기전 및 정량 측정, M4, 그리고 같은 부류의 결함이 반복된다는 관찰이다. 다만 업스트림이 이를 알았는지는 변경 이력에 없다는 것 외에 근거가 없다.

가능한 주제는 양자 시뮬레이터 스택의 조용한 정확성 결함이다. 오류가 나지 않고 노름도 보존되므로 일반적인 점검으로 잡히지 않으며, GPU와 CPU의 차분 시험으로 드러났다는 점이 핵심이다.

주장을 넓히려면 다음이 더 필요하다.

- **`main`에서의 실행:** 0.46.0 출시 후 또는 허가를 받아 M1~M4를 다시 돌린다. 지금은 코드만 읽었다.
- **도입 시점:** PR #579(0.35.0)부터 PR #1416까지의 릴리스에서 M1~M3가 어디서 시작되는지 실행으로 확인한다.
- **실사용 노출:** 공개 코드에서 `lightning.gpu`와 `qml.adjoint(QubitUnitary)`, 또는 5큐비트 이상의 구조적 QubitUnitary를 함께 쓰는 사례를 조사한다. 영향을 받은 공개 결과가 있는지가 가장 중요한 질문이나 현재 근거가 없다.
- **다른 시뮬레이터:** lightning.kokkos, Qiskit Aer, CUDA-Q 등에 유사한 구조가 있는지 확인한다. 현재 미확인이다.
- **탐지 방법:** 차분 시험을 체계화한다. 예를 들어 무작위 회로 생성으로 이 결함을 다시 찾을 수 있는지, 어떤 게이트 분포가 필요한지 측정한다.
- **미측정 항목:** 원소 1000개 이하에서 8자리 출력 정밀도 때문에 생기는 충돌, float64 반올림의 실제 빈도, M1이 안전한 클래스와 그렇지 않은 클래스의 전체 목록.
- **공개 시점:** 공개 이슈는 발견 시점을 남기지만 내용도 공개된다. 논문 전략이 있다면 게시 전에 고려한다.
