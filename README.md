# Few-Shot Writer-Specific Soft Prompt Tuning

PyTorch / Hugging Face TrOCR의 **Encoder-Output Prefix Tuning** 기본 구현입니다.
이미지 인코더 출력 앞에 학습 가능한 [prompt_length, encoder_hidden_size] 텐서를
붙입니다. 디코더 cross-attention은 이미지 특징과 프롬프트를 함께 참조합니다.
원본 모델 전체는 freeze 및 eval 상태이며 AdamW는 프롬프트만 갱신합니다.
인코더만 no_grad로 실행하고 디코더의 그래디언트 경로는 유지합니다.

## 환경

프로젝트 루트에서 실행하세요. 최초 설치와 사전학습 모델 로드에는 인터넷이 필요합니다.

```bash
uv venv
source .venv/bin/activate
uv sync
uv run python -m pytest -q
```

CUDA 환경은 설치된 PyTorch와 드라이버 호환성을 확인하세요. CPU 실행도 가능합니다.
uv.lock으로 의존성을 고정합니다.`

## 데이터

manifest는 손글씨 이미지 한 장당 객체 하나를 담는 JSONL 또는 JSON 배열입니다.
상대 이미지 경로는 manifest 폴더 기준으로 읽으며, 해당 위치에 파일이 없으면 실행 폴더에서 찾습니다.

```json
{"image":"images/a01.png","text":"A handwritten line","writer_id":"alice"}
{"image":"images/a02.png","text":"Another handwritten line","writer_id":"alice"}
```

실행 시 선택한 필자의 행에서 `--seed`를 기준으로 `--support-size`개를 뽑고, 남은 행 전체를 query로 평가합니다.
필자의 행이 support 크기와 `--min-query-size`의 합보다 적으면 실행을 중단합니다.
기본값은 support 5개와 최소 query 1개이며, `--shots`도 support 크기 옵션으로 쓸 수 있습니다.
기존 manifest에 `split` 필드가 있으면 무시합니다. 같은 이미지 경로의 중복은 거부합니다.

## 학습 및 비교

```bash
source .venv/bin/activate
uv run python main.py --manifest data/lines.jsonl --writer-id 000 \
  --min-query-size 2 --output runs/000
```

기본 학습 설정은 support 5줄, 프롬프트 길이 16, 40 epoch, 학습률 0.003입니다.
이 조합은 IAM 스윕의 18개 조합 중 전체 CER과 WER이 가장 낮았습니다
(CER 2.506%, WER 6.683%).

기본 모델(프롬프트 없음), 초기 무작위 프롬프트, 최적화된 프롬프트를 같은 query 이미지와 생성 설정으로 평가합니다.
프롬프트를 붙이기 전 인코더 출력은 `runs/encoder-cache/`에 저장합니다.
이미지의 절대 경로, 인코더 가중치와 버퍼, 전처리 설정이 같으면 학습 epoch, 평가, 재실행에서
출력을 재사용합니다. 같은 경로의 이미지 파일 내용은 그대로라고 가정합니다.
`--use-cache`가 기본값이며, 프로세스마다 고정된 인코더의 최초 사용 시 가중치 해시를 계산합니다.
실험 도중 PyTorch가 추적하는 인코더 상태나 연산 설정이 바뀌면 직접 인코딩합니다.
`--no-use-cache`를 지정하면 인코더 출력을 매번 계산합니다.
`--batch-size`는 학습 배치 크기이고, `--eval-batch-size`는 query 평가 배치 크기입니다.
기본값은 각각 2와 8입니다.
results.json에 설정, `support`와 `test`(query) 목록, epoch별 loss, 정답·예측,
corpus CER/WER를 기록합니다. 점수는 비율이며 낮을수록 좋습니다.
대소문자/구두점을 유지하고 jiwer 기본 공백 처리를 사용합니다.
초기/최종 프롬프트는 initial_prompt.pt / prompt.pt에 독립 저장되며
원본 모델 가중치는 포함하지 않습니다. 필자마다 별도 output 경로를 사용하세요.

학습 정답은 첫 텍스트 토큰부터 문장 끝 토큰(`</s>`)까지입니다. 디코더는 시작
토큰을 입력으로 받고, 학습 loss는 정답의 패딩 위치를 제외합니다.

```bash
uv run python main.py --manifest data/lines.jsonl --writer-id 000 \
  --support-size 5 --min-query-size 2 --seed 42 --prompt-length 16 \
  --load-prompt runs/000/prompt.pt --output runs/000-reloaded
```

불러올 때 writer ID, 모델 ID, 프롬프트 크기를 검증합니다.
재평가에서도 분할과 초기 프롬프트 비교를 다시 계산합니다.
같은 분할을 재현하려면 같은 manifest, 필자, support 크기, seed를 사용하세요.
--max-length는 정답 토큰 길이 상한이자 생성 최대 새 토큰 수입니다.
정답이 길면 잘라내지 않고 오류를 냅니다. --beams, --device, --model-id도
변경할 수 있습니다. 생성 길이 제한에 의한 잘림은 예측 결과에서 확인하세요.

### IAM 전체 저자 실험

```bash
source .venv/bin/activate
uv run python -m htr.all_writers --manifest data/lines.jsonl \
  --output runs/all-writers
```

전체 저자 실험은 manifest에 기록된 실제 `writer_id`로 행을 모은 뒤 분할합니다.
`000`처럼 앞에 0이 있는 ID는 manifest에 문자열로 기록합니다.
위 단일 실행 예시와 같은 설정을 사용합니다. 행이 부족한 저자는 query를 가능한 한
2개 이상 확보한 뒤 support를 줄입니다. 행이 2개인 저자는 1개씩 나눕니다.

저자별 결과와 프롬프트는 `runs/all-writers/<writer_id>/`에 저장됩니다.
`summary.json`에는 전체, 기본 분할, 조정 분할의 corpus CER/WER와 저자별
CER/WER의 평균이 기록됩니다. `writer_metrics.csv`에는 저자별 점수가 들어 있습니다.
설정과 저자별 분할이 같으면 기존 완료 결과를 재사용합니다. 다른 설정으로 전체 저자
실험을 다시 실행하려면 새 `--output` 경로를 지정하세요. 정답에서 `<s>`를 제거한
방식으로 다시 학습할 때는 전체 저자 실험과 스윕 모두 새 `--output` 경로를 지정하세요.
여러 GPU에서 실행할 때는 각 프로세스에 같은 `--shards N`과 서로 다른
`--shard INDEX`(0부터 시작)를
지정하고, 모두 끝나면 같은 실험 설정으로 `--summary-only`를 실행하세요.

### 하이퍼파라미터 스윕

프로젝트 루트에서 실행합니다.

```bash
source .venv/bin/activate
uv run python scritps/sweep.py
```

옵션을 생략하면 기본 학습 설정으로 한 조합을 실행합니다. 기존 18개 조합을
비교하려면 학습률, 프롬프트 길이, epoch에 각각 여러 값을 지정합니다.

```bash
uv run python scritps/sweep.py --lr 0.0003 0.001 0.003 --prompt-length 8 16 --epochs 5 20 40
```

여러 GPU를 사용하려면 명령에 `--gpus 0 1`처럼 사용할 GPU ID를 추가합니다.
각 조합에서 query가 많은 저자부터 배정하며, 현재 배정된 query 수가 가장 적은 GPU에
다음 저자를 추가합니다. GPU별 프로세스는 sweep 내내 모델과 인코더 해시를 재사용합니다.
동일한 저자의 query 목록을 사용하는 조합들은 `base` 예측을 공유합니다.
`untrained_prompt` 예측도 query 목록과 프롬프트 길이가 같으면 공유합니다.
각 조합의 `optimized_prompt`는 학습 후 평가합니다.
`--manifest`와 `--output`으로 입력과 저장 경로를 지정할 수 있으며, 기본값은
각각 `data/lines.jsonl`과 `runs/sweep`입니다.

조합별 `summary.json`, `writer_metrics.csv`, 저자별 예측과 프롬프트는
`runs/sweep/`의 각 조합 폴더에 저장됩니다. 비교용 `runs/sweep/sweep_metrics.csv`에는
완료된 조합의 설정과 세 조건의 CER·WER가 기록됩니다.

### 저자 단위 메타러닝

메타 학습은 저자마다 하나의 태스크를 만드는 First-Order MAML 방식입니다.
각 에피소드에서 서로 겹치지 않는 support와 query를 뽑습니다.
support에서는 TrOCR를 평가 모드로 두고, 매 epoch에 섞은 미니배치마다 AdamW를 적용해
저자별 임시 프롬프트를 만듭니다. 이 프롬프트로 계산한 query loss로 기본적으로
**TrOCR 인코더·디코더 전체와 공유 초기 프롬프트**를
AdamW로 갱신합니다. `--freeze-backbone`을 지정하면 TrOCR를 고정하고 **공유 초기
프롬프트만** 갱신합니다. AdamW 업데이트 전에 전체 그래디언트 노름을 1로 제한합니다.
[First-Order MAML 참고 논문](https://arxiv.org/abs/1803.02999)

```bash
source .venv/bin/activate
uv run python -m htr.meta_learning train --manifest data/lines.jsonl \
  --output runs/meta-learning --support-size 5 --query-size 5 \
  --meta-epochs 3 --meta-batch-size 2 --inner-epochs 40 --inner-lr 0.003 \
  --backbone-lr 1e-5 --prompt-lr 0.003
```

백본을 고정한 실험은 별도 출력 경로에서 실행할 수 있습니다.

```bash
uv run python -m htr.meta_learning train --manifest data/lines.jsonl \
  --freeze-backbone --output runs/meta-prompt-only
```

같은 manifest와 `--seed`로 `--eval-fraction`(기본 0.2)만큼의 저자를 평가용으로
분리합니다. 메타 학습은 epoch마다 각 학습 저자의 support와 query를 다시 뽑으며,
`--meta-batch-size`명의 query loss를 평균 내어 한 번 갱신합니다. `--batch-size`는
한 번에 모델에 넣는 이미지 수입니다. 정해진 수의 에피소드용 행이 부족한 저자는
학습에서 제외합니다.

- `meta_init.pt`에는 학습된 가중치를 저장합니다. `--freeze-backbone` 모드에서는 초기
  프롬프트 텐서만 저장하며, 평가 시 `--model-id`에 해당하는 원본 TrOCR를 불러옵니다.
- `training_log.json`에는 실험 설정과 저자 분할을 기록하고 매 epoch가 끝날 때
  `query_losses`에 값을 추가합니다.

각 학습 실행에 별도 출력 경로를 사용하세요. 새 체크포인트를 평가하거나 옮길 때는
`meta_init.pt`와 `training_log.json`을 같은 폴더에 두세요. 설정과 로그가 들어 있는
이전 체크포인트도 같은 평가 명령으로 읽을 수 있습니다.

```bash
uv run python -m htr.meta_learning evaluate \
  --checkpoint runs/meta-learning/meta_init.pt --output runs/meta-eval
```

평가는 학습 시 지정한 평가 저자만 대상으로 합니다. 저자마다 같은 백본과 support를
사용해 메타 학습 초기화와 무작위 초기화에 동일한 학습 순서로 프롬프트 튜닝을 적용합니다.
메타 학습과 평가의 프롬프트 튜닝은 스윕과 같은 AdamW 학습 루프를 사용합니다.
`train`의 `--inner-epochs`(`--inner-steps`도 사용 가능)와 `--inner-lr`의 기본값은
40 epoch과 0.003입니다. `evaluate`는 학습에 기록된 AdamW 설정을 따르며, 이전 SGD
체크포인트에서는 40 epoch과 0.003을 사용합니다. `evaluate`의 `--epochs`와 `--lr`로
이 값을 바꿀 수 있습니다.

같은 query에서 `initial_prompt`(튜닝 전 메타 초기화), `adapted_prompt`(튜닝 후 메타
초기화), `random_adapted_prompt`(튜닝 후 무작위 초기화)의 CER·WER를 비교합니다.
평가 query는 support를 제외한 모든 행입니다. `results.json`에 저자별 support/query,
정답, 예측, CER·WER와 corpus/저자 평균 점수를 저장합니다. manifest, support 크기,
배치 크기, seed는 체크포인트의 학습 설정을 따르며 평가 명령에서 지정할 수 있습니다.
체크포인트를 불러올 때는 학습에 사용한 `--model-id`의 모델 설정과 프로세서가 필요합니다.

## 구조 및 검증 범위

- htr/model.py: prefix 결합, freeze, 생성, 필자별 저장/복원
- htr/data.py: manifest 로드, 실행 시 support/query 분할, 이미지 로드, padding label의 -100 마스킹
- htr/experiment.py: 최적화, CER/WER, CLI 실험 기록
- `htr/meta_learning.py`에서 저자 단위 메타 학습, 초기화 체크포인트 저장, hold-out 평가를 실행합니다.
- tests/test_core.py: 작은 무작위 ViT + TrOCR로 실제 forward/backward/generate,
  프롬프트 변경, 원본 가중치 불변, 저장 복원, 분리 검증

테스트는 모델 다운로드 없이 실행됩니다. 실제 사전학습 모델과 사용자 데이터의
인식 성능 검증은 별도 실험이 필요합니다. Few-shot 튜닝이 항상 성능을 개선한다고
가정하지 않습니다. 기본 체크포인트는 영어 손글씨를 대상으로 합니다.

API 참고: [VisionEncoderDecoderModel 공식 문서](https://huggingface.co/docs/transformers/en/model_doc/vision-encoder-decoder).
