# 소량의 필기 예시를 활용한 Soft Prompt 기반 필자 적응형 손글씨 인식

한 줄의 영어 손글씨 이미지를 텍스트로 변환하는 TrOCR을 필자당 최대 5줄의 정답 예시로 적응시킨다. **TrOCR 가중치를 고정한 채 필자별 소프트 프롬프트만 학습**하므로 여러 필자가 같은 모델 가중치를 공유할 수 있다.

ViT 인코더가 이미지에서 얻은 벡터열 앞에 학습 가능한 프롬프트 벡터를 붙인다. 디코더는 교차 어텐션으로 프롬프트와 이미지 표현을 함께 참조한다. 적응 단계에서는 예측과 정답 토큰 사이의 교차 엔트로피로 프롬프트를 업데이트한다. 구현에서는 가중치 감쇠를 0으로 둔 AdamW를 사용한다.

## 실험 결과

### 필자별 프롬프트 튜닝

IAM 영어 손글씨 13,353줄을 657명의 필자별로 묶었다. 각 필자에게서 최대 5줄을 적응에 사용하고 나머지를 평가하였다. 줄이 적은 필자는 평가용으로 가능하면 2줄을 확보한 뒤 적응용 줄 수를 줄였다. 18개 설정을 모두 동일한 평가용 10,114줄에서 비교하였다.

| 설정 | 전체 CER | 전체 WER |
| --- | ---: | ---: |
| 기본 TrOCR | 2.801% | 7.033% |
| 학습률 0.001, 길이 16, 40 에포크 | 2.796% | 7.021% |
| 학습률 0.003, 길이 8, 40 에포크 | 2.524% | 6.706% |
| **학습률 0.003, 길이 16, 40 에포크** | **2.506%** | **6.683%** |

최적 설정에서 기본 TrOCR 대비 문자 오류율(CER)은 **10.52%**, 단어 오류율(WER)은 **4.98%** 상대 감소하였다. CER과 WER은 각각 문자와 단어 단위의 치환·삭제·삽입 횟수를 정답의 문자 수와 단어 수로 나눈 값이다. 평가에서는 대소문자와 구두점을 구분한다.

필자별로 보면 CER은 146명에서 감소하고 415명에서 동일했으며 96명에서 증가하였다. 대문자로만 필기한 294번 필자의 CER은 79.33%에서 14.86%로 줄었고, 이 사례가 전체 문자 편집 오류 순감소의 약 71%를 차지하였다. 해당 필자를 제외한 CER은 2.553%에서 2.466%로 감소하였다. 250번 필자의 경우 학습 손실이 계속 줄었지만 평가 오류는 20 에포크에서 가장 낮아, 적은 예시에 과적합했을 가능성이 있다.

### 공통 초기 프롬프트 메타러닝

필자마다 하나의 태스크를 구성해 First-Order MAML을 적용하였다. 내부 루프에서는 필자의 적응용 5줄로 임시 프롬프트를 학습하고, 외부 루프에서는 별도의 5줄에서 계산한 손실로 공통 초기 프롬프트를 갱신한다. 백본도 함께 갱신한 실험에서는 인식 성능이 하락해 최종 실험에서는 백본을 고정하였다.

필자를 학습 후보 526명과 평가용 131명으로 나누었다. 에피소드에 필요한 10줄을 확보할 수 있는 후보 338명이 실제 메타 학습에 참여하였다. 평가에서는 131명 각각의 적응용 5줄을 사용하고 나머지 총 1,742줄을 평가하였다.

| 초기화 및 적응 조건 | 전체 CER | 전체 WER | 필자 평균 CER | 필자 평균 WER |
| --- | ---: | ---: | ---: | ---: |
| 메타 초기화, 적응 전 | 2.3458% | 6.1005% | 3.2217% | 7.7576% |
| 메타 초기화, 적응 후 | **2.2935%** | 6.0540% | **3.1348%** | 7.6817% |
| 무작위 초기화, 적응 후 | 2.3310% | **6.0008%** | 3.1450% | **7.5950%** |

같은 예시와 학습 설정으로 적응했을 때 메타 초기화의 전체 CER은 무작위 초기화보다 0.0375%p 낮았고, 전체 WER은 0.0532%p 높았다. 초기화의 효과는 지표에 따라 달랐다.

### 결론 및 한계

소프트 프롬프트만 학습해도 IAM에서 필자별 적응 효과를 관찰할 수 있었고, 대문자처럼 기본 모델이 잘 반영하지 못한 필기 특성에서 큰 개선이 나타났다. 효과의 크기는 필자와 학습 설정에 따라 달랐다.

기본 TrOCR은 이미 IAM에서 미세조정된 모델이다. 또한 동일한 평가용 줄로 18개 설정을 비교해 최적 설정을 선택하였다. 따라서 위 수치는 해당 IAM 분할에서의 비교로 해석해야 한다. 처리 속도와 메모리 사용량은 별도로 측정하지 않았다.

## 재현 방법

### 1. 환경과 데이터 준비

프로젝트 루트에서 실행합니다. 최초 의존성 설치와 TrOCR 모델 다운로드에는 인터넷이 필요합니다.

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

IAM의 줄 이미지와 ASCII 메타데이터를 받아 아래처럼 배치합니다. [IAM 공식 다운로드 페이지](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database)

```text
data/
├── forms.txt
├── lines.txt
├── lines/
│   └── a01/a01-000u/a01-000u-00.png
└── process.ipynb
```

[`data/process.ipynb`](data/process.ipynb)의 셀을 순서대로 실행하면 `data/lines.jsonl`이 생성됩니다. 터미널에서 같은 셀을 실행하려면 아래 명령을 사용하세요.

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path

notebook = Path("data/process.ipynb")
scope = {}
for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), str(notebook), "exec"), scope)
PY
```

manifest의 각 행에는 프로젝트 루트 기준 이미지 경로, 정답 텍스트, 필자 ID가 들어갑니다. IAM 원본 데이터, 생성된 manifest 및 `runs/` 출력은 Git에서 제외됩니다.

### 2. 한 필자로 동작 확인

```bash
uv run --locked python main.py --manifest data/lines.jsonl --writer-id 611 \
  --support-size 1 --epochs 1 --device cpu --no-use-cache --output runs/smoke-test
```

필자 한 명의 적응용 1줄과 평가용 1줄로 실행을 확인합니다. `results.json`에 설정, 분할, 예측과 오류율이 기록되며, 초기 및 학습 후 프롬프트는 각각 `initial_prompt.pt`, `prompt.pt`에 저장됩니다. 같은 분할에서 저장된 프롬프트를 평가하려면 동일한 manifest·필자·seed·적응용 줄 수를 지정하고, `--load-prompt runs/smoke-test/prompt.pt`와 새 출력 경로를 추가합니다.

### 3. 전체 필자와 18개 설정 비교

보고서의 최적 설정만 실행하려면 다음 명령을 사용합니다.

```bash
uv run --locked python -m htr.all_writers --manifest data/lines.jsonl \
  --support-size 5 --min-query-size 2 --prompt-length 16 --epochs 40 \
  --lr 0.003 --seed 42 --device cuda --output runs/reproduce-best
```

보고서의 전체 비교는 스윕 기본값으로 실행합니다. 학습률은 0.0003·0.001·0.003, 프롬프트 길이는 8·16, 에포크는 5·20·40입니다. 적응용 줄 수는 최대 5, 학습 배치 크기는 2, 평가 배치 크기는 8이며 seed는 42입니다.

```bash
uv run --locked python scritps/sweep.py --manifest data/lines.jsonl \
  --output runs/reproduce-sweep
```

스윕은 CUDA를 사용할 수 있으면 GPU를 사용합니다. 여러 GPU를 지정하려면 `--gpus 0 1`을 추가합니다. `sweep_metrics.csv`에 18개 설정의 점수가 모이고, 각 설정 폴더의 `summary.json`과 `writer_metrics.csv`에서 집계와 필자별 결과를 확인할 수 있습니다. 보고서의 기본 및 적응 후 점수는 각각 `base`와 `optimized_prompt`입니다. JSON과 CSV의 오류율은 비율로 저장되므로 백분율로 표시할 때 100을 곱합니다.

### 4. 백본을 고정한 메타러닝

```bash
uv run --locked python -m htr.meta_learning train --manifest data/lines.jsonl \
  --freeze-backbone --support-size 5 --query-size 5 --prompt-length 16 \
  --meta-epochs 3 --meta-batch-size 2 --inner-epochs 40 --inner-lr 0.003 \
  --prompt-lr 0.003 --eval-fraction 0.2 --seed 42 --device cuda \
  --output runs/reproduce-meta

uv run --locked python -m htr.meta_learning evaluate --manifest data/lines.jsonl \
  --checkpoint runs/reproduce-meta/meta_init.pt --epochs 40 --lr 0.003 \
  --device cuda --output runs/reproduce-meta-eval
```

`meta_init.pt`와 `training_log.json`은 같은 폴더에 보관하세요. 평가 명령은 로그에 기록된 평가용 필자 목록을 읽습니다. 학습 중 `--query-size 5`는 에피소드당 평가 줄 수이며, 최종 평가에서는 각 필자의 적응용 5줄을 제외한 모든 줄을 사용합니다. 평가 결과는 `runs/reproduce-meta-eval/results.json`에 저장되며, 비교 조건의 키는 `initial_prompt`, `adapted_prompt`, `random_adapted_prompt`입니다.

모든 재현 명령은 기본 모델 `microsoft/trocr-base-handwritten`을 사용합니다. 새 실험은 별도의 `--output` 경로에서 시작하고, 분할을 재현하려면 동일한 manifest와 seed를 사용하세요. 기본 실험과 스윕의 인코더 캐시는 이미지 경로를 기준으로 기존 특징을 재사용합니다. 같은 경로의 이미지를 교체했다면 `--no-use-cache`로 실행하세요.

## 주요 코드와 참고 자료

- [`htr/model.py`](htr/model.py)에서 프롬프트를 인코더 출력에 결합하고 필자별 프롬프트를 저장합니다.
- [`htr/experiment.py`](htr/experiment.py)와 [`htr/all_writers.py`](htr/all_writers.py)에서 필자별 학습, 평가 및 집계를 수행합니다.
- [`htr/meta_learning.py`](htr/meta_learning.py)에서 공통 초기 프롬프트를 학습하고 평가용 필자에서 검증합니다.
- [TrOCR 논문](https://doi.org/10.1609/aaai.v37i11.26538) · [TrOCR 모델 카드](https://huggingface.co/microsoft/trocr-base-handwritten) · [MAML 논문](https://proceedings.mlr.press/v70/finn17a.html)
