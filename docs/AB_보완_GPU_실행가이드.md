# A·B 보완 실험 GPU 실행 가이드

작성일: 2026-11-25. 설계 근거는 [A·B 보완 계획](../reports/다음_GPU_AB_보완계획.md), 고정 설정은 [followup_ab/plan.json](../followup_ab/plan.json), 코드는 [followup_ab/pipeline.py](../followup_ab/pipeline.py)다.

## 무엇을 돌리나

기존 Qwen2.5-1.5B / GSM8K 환경에 **A(노이즈 없는 T=0.5)** 와 **B(베이스라인 논문의 원형 Uniform U(0, α))** 만 새로 생성한다. C·D·E·Greedy는 기존 결과의 응답 k=0..7을 그대로 쓴다. 주 비교는 **D−B**다.

| 단계 | 내용 | 신규 응답 | 장치 |
| --- | --- | ---: | --- |
| smoke | 개발 10문항에서 A·C를 K8로 생성해 기존 K16의 앞 8개와 대조 | 160 | GPU |
| dev | 개발 50문항 × B의 α 6개(0.01~0.11) | 2,400 | GPU |
| select | α_B 선택, test 소요 시간 예상, 보완 연구 LOCK 기록 | 0 | CPU |
| test | test 1,319문항 × A, B | 21,104 | GPU |
| analyze | 첫 K8 AUROC 표와 D−B 등 비교, 부트스트랩 10,000회 | 0 | CPU |

기존 실행기·설정·LOCK·V1.4 결과는 건드리지 않는다. 새 산출물은 모두 `outputs/followup_ab/` 아래에 생긴다.

## 사용할 GPU: T4

2026-11-25에 RunYourAI에서 A5000이 대여 중이어서 **NVIDIA T4(16 GB)** 로 진행하기로 했다. 4코어·15 GB RAM 머신(2,051원/시간)이면 충분하고, 여유를 두려면 8코어·31 GB(2,443원/시간)를 고른다.

- 예상 시간은 한 대 기준 33~53시간이다. 기존 A5000 기록에서 환산한 추정이며 T4 실측은 없다.
- T4 한 대에서 A와 B를 동시에 돌리지 않는다. 합쳐 약 16 GB라 메모리가 모자란다.
- 기존 C·D·E는 A5000에서 생성했다. GPU가 다르면 반올림 차이로 일부 응답이 달라질 수 있으므로 smoke 단계의 일치율을 보고서에 함께 적는다.
- torch 2.6.0, transformers 4.50.0은 기존과 같은 버전으로 설치한다.

**실제 실행 기록 (2026-11-25)**: T4 8코어 머신에서 16:41(KST)에 시작했다. 사용자 결정으로 **smoke 대조를 생략**했고(`plan.json`의 `smoke.required: false`), `prepare`와 `final`을 멈춤 없이 이어서 실행했다. 따라서 T4·K8 응답과 기존 A5000·K16 응답의 일치율은 측정하지 않았다. 아래 3절의 smoke 설명은 생략하지 않을 때의 절차다. 코드는 GitHub에 올리지 않고 `scp`로 전송했으며, 개발 초기 9문항의 실측 속도는 문항당 평균 20.6초였다.

## 대여 전에 이 PC에서 끝낸 것

- 재사용할 기존 결과 7개(test Greedy·C·D·E, 개발 Greedy·A·C)를 `outputs/followup_ab_reuse.tar.gz`(약 10 MB)로 묶었다. SHA-256은 `0d54fef04a235e8aa611142bc0bf396ccf52e0f76a0fe6e9b7555b1d33514d45`이다.
- 각 파일의 해시를 `plan.json`에 고정했고 `preflight` 단계가 통과했다. 기본 설정 해시도 기존 C·D·E 실행과 같다(`1600c02d…`).
- 단위 테스트 9개(`tests/test_followup_ab.py`)와, 기존 응답을 대역으로 넣은 select·analyze 모의 실행이 통과했다.
- **GPU 생성 경로(모델 로딩~응답 생성)는 이 PC에서 실행해 보지 못했다.** smoke 단계가 그 첫 검증이다.

## 1. 머신 준비

접속·대여 절차는 [RunYourAI 가이드](RunYourAI_A5000_실행가이드.md) 1절과 같고, 머신만 T4를 고른다. 접속 직후 GPU가 비어 있는지 먼저 본다. 지난 대여에서 프로젝트와 무관한 채굴 프로세스가 관찰됐다. 모르는 프로세스가 GPU를 쓰고 있으면 임의로 종료하지 말고 머신을 교체한다.

```bash
nvidia-smi
```

코드와 환경을 준비한다. 지난 실험은 torch 2.6.0+cu124, transformers 4.50.0이었다. 드라이버가 허용하면 같은 버전을 쓴다.

```bash
git clone https://github.com/kim1034/2026-GenAI-project.git
cd 2026-GenAI-project
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-gpu.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

고정 revision의 모델을 캐시에 받는다. 토크나이저는 캐시에서만 읽도록 돼 있어 이 단계를 건너뛰면 실패한다.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")'
```

## 2. 기존 결과 올리기

이 PC의 PowerShell에서 실행한다. 키 경로와 접속 주소는 대시보드의 SSH 정보로 바꾼다.

```powershell
scp -i <PEM 경로> "D:\2026-생성형 AI 프로젝트\outputs\followup_ab_reuse.tar.gz" <사용자>@<주소>:~/2026-GenAI-project/
```

GPU 머신에서 해시를 확인하고 푼다.

```bash
sha256sum followup_ab_reuse.tar.gz
mkdir -p outputs/followup_ab && tar -xzf followup_ab_reuse.tar.gz -C outputs/followup_ab
python -m pytest -q tests/test_followup_ab.py
python -m followup_ab.pipeline preflight
```

`preflight`가 `"preflight": "ok"`를 출력하고 `git_clean`이 `true`여야 한다.

## 3. 준비 실행 (smoke → dev → select)

접속이 끊겨도 계속 돌도록 tmux 안에서 실행한다.

```bash
tmux new -s ab
python -m followup_ab.pipeline prepare 2>&1 | tee -a outputs/followup_ab/prepare.log
```

- **smoke 통과 기준**: A와 C 모두, 새 K8 응답의 추출 답이 기존 K16 앞 8개와 90% 이상 일치. 토큰 단위 일치율도 `outputs/followup_ab/smoke.json`에 남는다. 배치 크기가 달라 완전히 같지 않을 수 있다. 실패하면 파이프라인이 멈추며, 원인을 확인하기 전에는 진행하지 않는다. 90%는 이번 준비에서 정한 값이다.
- **select 결과**: 마지막 줄에 `selected_alpha_B`, `test_forecast_hours`가 나온다. 상세는 `outputs/followup_ab/selection.json`.
- 선택 규칙은 V1.4와 같다. A 대비 다수결 정확도 하락 ≤ 0.05, INVALID 증가 ≤ 0.05인 후보 중 최고 AUROC에서 0.005 이내인 가장 작은 α. 만족하는 후보가 없으면 α=0.01과 `no_feasible`이 기록된다.
- select가 끝나면 `outputs/followup_ab/LOCK.json`이 생긴다. 이후 `plan.json`을 바꾸면 test가 실행되지 않는다. 결과를 본 뒤 α나 문항을 바꾸지 않는다.

**smoke가 끝나면(시작 후 15~30분) 먼저 속도를 본다.** `smoke.json`의 `seconds_per_problem`이 문항당 실제 시간이다. 전체 2,958문항 실행을 30시간 안에 끝내려면 평균 36초 이하여야 한다. 이를 크게 넘으면 아래 "T4 두 대로 나누기"를 쓰거나 더 빠른 GPU가 풀리기를 기다린다. 예상치는 개발 문항 실측 기반이라 상한이 아니다. 참고로 지난 A5000 K16 본시험은 조건당 13~28시간이 걸렸다(외부 프로세스 영향 포함).

## 4. 본 실행 (test → analyze)

```bash
python -m followup_ab.pipeline final 2>&1 | tee -a outputs/followup_ab/final.log
```

A를 먼저, B를 다음에 돌린다. 문항마다 저장하므로 중단되면 **같은 명령을 다시 실행**하면 이어서 한다. 진행률은 로그의 `completed`/`total`로 본다. 중간 결과로 효과를 계산하지 않는다.

끝나면 `outputs/followup_ab/analysis/report.md`(표)와 `analysis.json`(원 수치)이 생긴다.

### T4 두 대로 나누기 (선택)

비용은 같고 전체 시간이 절반 가까이 준다. 난수가 문항·응답 번호로 고정돼 있어 결과는 한 대에서 순서대로 돌린 것과 같다.

1. 첫 번째 머신에서 3절의 `prepare`를 끝낸다.
2. 두 번째 머신을 1절대로 준비한다(기존 결과 묶음은 올릴 필요 없다). 첫 번째 머신의 `outputs/followup_ab/LOCK.json`을 두 번째 머신의 같은 경로에 복사한다.
3. 두 머신에서 각각 실행한다.

```bash
python -m followup_ab.pipeline test --condition A 2>&1 | tee -a outputs/followup_ab/test_A.log
```

```bash
python -m followup_ab.pipeline test --condition B 2>&1 | tee -a outputs/followup_ab/test_B.log
```

4. 두 번째 머신의 `outputs/followup_ab/outputs/`(samples와 manifests)를 첫 번째 머신의 같은 경로로 복사한 뒤, 첫 번째 머신에서 분석한다.

```bash
python -m followup_ab.pipeline analyze
```

분석은 **Python 3.12 이상**에서 돌린다. 기존 V1.4 분석이 3.12에서 실행됐고, 3.12부터 `sum()`의 부동소수점 합산 방식이 달라져 엔트로피 동점 처리에 영향을 준다. 이 PC의 Python 3.11로 돌리면 AUROC가 소수점 넷째 자리에서 달라질 수 있다.

## 5. 백업과 반납

```bash
tar -czf followup_ab_results.tar.gz --exclude=outputs/followup_ab/banks --exclude=outputs/followup_ab/reuse outputs/followup_ab
sha256sum followup_ab_results.tar.gz
python -m pip freeze > outputs/followup_ab/pip_freeze.txt
```

이 PC에서 내려받고 해시가 같은지 확인한 뒤 반납한다. 노이즈 뱅크(약 380 MB)는 같은 코드로 다시 만들 수 있어 제외했다.

```powershell
scp -i <PEM 경로> <사용자>@<주소>:~/2026-GenAI-project/followup_ab_results.tar.gz "D:\2026-생성형 AI 프로젝트\outputs\"
```

## 보고서에 함께 적을 한계

- 기존 C·D·E 결과를 본 뒤 추가한 **사후 보완 비교**다.
- 추정량은 첫 K8 AUROC로, V1.4의 '두 K8 묶음 평균'과 다르다. V1.4의 D−C 결론을 대체하지 않는다.
- 새 A·B는 T4에서 8행 배치로, 기존 C·D·E와 Greedy 라벨은 A5000에서 16행·1행 배치로 생성됐다. 이번 실행은 smoke 대조를 생략했으므로 두 환경의 일치율을 측정하지 않았다는 점을 적는다.
- B의 α는 개발 50문항·단일 seed로 고른 값이며 Qwen의 최적 Uniform이라고 할 수 없다.
- 베이스라인 방법을 같은 환경에 적용한 비교이지, 원논문 모델·수치의 재현이 아니다.
