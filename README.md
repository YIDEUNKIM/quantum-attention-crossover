# Quantum attention crossover

단일 어텐션 헤드의 양자 회로를 GPU 어텐션과 비교한 연구입니다. 입력 준비, 출력 측정, 오류 정정에 필요한 자원을 포함해 양자 회로가 GPU보다 빨라질 조건을 추정합니다. 실험별 측정값과 해석은 [연구 보고서](docs/report.md), 회로 구성은 [명세](docs/spec.md), 하드웨어와 모델 가정은 [설정 파일](configs/assumptions.yaml)에 있습니다.

## 저장된 결과 확인

`results/`에는 보고서에 사용한 표와 그림, 실행 로그가 있습니다. `results/provenance.json`에서 결과 파일별 SHA-256과 생성 스크립트를 확인할 수 있습니다. 아래 명령은 저장소 루트에서 Python 3.12 환경을 만들고 결과 파일을 검증합니다. 실험에 사용한 플랫폼은 Linux이며, 전체 테스트와 GPU 벤치마크에는 CUDA 12.8용 PyTorch 및 호환 NVIDIA GPU가 필요합니다.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pytest tests/test_results_integrity.py -q
```

## 체크포인트와 실험 재현

`checkpoints/retrain/runs/`에는 72회 학습의 모델 가중치(`.pt`)와 각 실행의 기록(`.json`)이 있습니다. 가중치는 Git LFS로 관리합니다. Git LFS를 설치한 뒤 저장소 루트에서 `git lfs pull`을 실행하면 기존 클론에서도 실제 가중치를 받을 수 있습니다. 표·그림 확인만 필요하면 `GIT_LFS_SKIP_SMUDGE=1`을 설정하고 클론해 가중치 다운로드를 생략할 수 있습니다.

고정된 데이터셋 버전에서 만든 입력 캐시는 `src/retrain/retrain_data.py`가 필요할 때 다시 생성합니다. GPU 실험의 실행 순서와 재현 시 주의할 점은 [보고서 8절](docs/report.md#8-재현)에 있습니다. 전체 테스트는 가중치를 받은 뒤 `.venv/bin/python -m pytest tests -q`로 실행합니다.
