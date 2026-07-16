# AO Prediction

저궤도 우주환경에서의 원자산소(AO, Atomic Oxygen)에 의한 고분자 재료의 침식률(erosion yield)을 예측하기 위한 회귀 머신러닝 파이프라인입니다. NASA MISSE-2 실험에서 측정된 `MISSE-2 erosion yield (cm^3/atom)` 값을 타깃으로, 고분자의 물리·화학적 특성으로부터 침식률을 추정합니다.

## 프로젝트 개요

- **타깃 변수**: `MISSE-2 erosion yield (cm^3/atom)` (10⁻²⁴ ~ 10⁻²⁵ cm³/atom 수준의 매우 작은 값)
- **특성(features)**: 밀도, 분자량, 반복단위 부피, 분자 파라미터, 인장 탄성률, 유전상수, 열전도도, 굴절률, 부피 저항, 산소 지수, 유리전이온도, 아웃가싱 손실률, 선팽창계수 등 고분자의 수치형 물성치
- **데이터 규모**: 약 30~40개의 고분자 시료 × 10여 개의 수치형 특성 (소규모 데이터)
- **접근 방식**: 타깃 값의 스케일이 매우 작고 자릿수가 넓으므로 `log10(y + ε)` 변환을 적용하고, 5-fold 교차검증으로 OOF(out-of-fold) 성능을 평가

## 데이터 파일

| 파일 | 설명 |
|---|---|
| `properties_database_STAR_MISSE2_Filtered.csv` | 기본 데이터셋 (분자 특징 블록 포함) |
| `properties_database_STAR_MISSE2_Filtered_nonx.csv` | "x" 컬럼 제외 버전(베이스라인 학습용) |
| `properties_database_STAR_MISSE2_Filtered_x.csv` | 분자 특징 블록을 단일 `Molecular Parameter`로 치환한 버전 |
| `test.csv` | 침식률 측정값이 비어 있는 미관측 고분자 — 학습된 모델로 예측 대상 |
| `gpt test.csv` | (참고용) GPT 기반 보조 데이터 |

타깃 컬럼이 비어 있는 행은 학습 시 자동 제외되며, 특성 결측값은 fold별로 중앙값(median) 임퓨테이션 후 표준화됩니다. CSV 컬럼 중 90% 이상이 float 변환 가능한 컬럼만 자동으로 수치형 특성으로 선택됩니다.

## 디렉터리 구조

```
.
├── scripts/                          # 실행 진입점 (CLI)
│   ├── train_and_evaluate.py         # ★ train CSV로 학습 + test CSV로 평가 일괄 수행 (권장)
│   ├── run_experiment.py             # 멀티 모델 + 튜닝 + 데이터셋 비교
│   ├── run_ridge.py                  # RidgeCV 단독 실행
│   ├── train_and_predict_all_models.py  # 모델별 학습 + test.csv 즉시 예측
│   └── predict_erosion_yield.py      # 저장된 .pkl 로드 후 외부 CSV 추론
├── src/                              # 핵심 모듈
│   ├── data.py                       # CSV 로딩 및 수치형 특성 자동 감지
│   ├── features.py                   # (경량) 표준화 전처리기
│   ├── models.py                     # 모델 레지스트리 / 하이퍼파라미터 그리드
│   ├── train_eval.py                 # CV, 타깃 변환, 튜닝, 리포트, 피처 중요도
│   └── viz.py                        # 리더보드/parity/잔차 플롯 생성
├── tests/
│   └── test_sanity.py                # 데이터 로딩·타깃 변환·리포트 새너티 테스트
├── runs/                             # (출력) 실험 산출물
├── predictions/                      # (출력) 추론 결과
├── Makefile                          # 표준 실행 타깃
└── requirements.txt
```

## 권장 실행 — `scripts/train_and_evaluate.py`

학습 CSV로 모델을 학습하고 테스트 CSV로 평가하는 전체 흐름을 단일 명령으로 수행합니다.

```powershell
python scripts/train_and_evaluate.py `
    --dataset properties_database_STAR_MISSE2_Filtered_nonx.csv `
    --testset test.csv
```

### 현재 최고 성능 (이 스크립트 기준)

| 모델 | Test RMSE | Test R² | R² 95% CI |
|---|---:|---:|---:|
| **VotingBlender** (equal, log-space) | **1.08e-24** | **0.394** | [-0.71, 0.81] |
| RidgeCV | 1.17e-24 | 0.287 | [-1.15, 0.81] |
| RandomForestRegressor | 1.19e-24 | 0.263 | [-0.43, 0.66] |
| LassoCV | 1.30e-24 | 0.125 | [-1.52, 0.77] |
| GradientBoostingRegressor | 1.35e-24 | 0.053 | [-0.76, 0.20] |

기존 R²=0.33 대비 **약 0.06 개선**. small-data CV의 함정(SLSQP overfit)을 1-SE 규칙으로 회피해 균등 가중치(`equal`)를 자동 선택한 결과입니다. 테스트셋 13개 샘플은 표본이 작아 부트스트랩 95% CI 폭이 매우 넓다는 점에 유의해야 합니다.

수행 단계:

1. 학습 CSV 적재 + 수치형 특성 자동 선택 (선택적으로 `--feature_select_k`)
2. **Null/permutation baselines** — predict-mean & shuffled-target Ridge로 성능 하한선 설정
3. **RepeatedKFold 교차검증** (`n_splits × n_repeats` = 25 fold) + RF/GB의 **nested GridSearchCV** 튜닝
4. **VotingBlender 가중치 후보** 생성:
   - `equal` — log 공간 균등 가중
   - `inverse_log_rmse` — 기준 모델별 1/log-RMSE
   - `slsqp` — SLSQP 최적화 (제약: w ≥ 0, ∑w = 1)
   - `slsqp_l2` — 균등 분포로의 shrinkage 정규화 추가
5. **Nested CV로 가중치 스킴 자동 선택** — inner CV log-RMSE가 가장 낮은 후보를 채택 (테스트셋 미사용)
6. **80/20 holdout 점검** — 별도 단일 split으로 leakage/CV-홀드아웃 불일치 검출
7. 학습 데이터 전체로 최종 모델 재학습 → 테스트 CSV 예측 + **부트스트랩 95% CI** 산출
8. 산출물: parity plot, RidgeCV 계수, GB tree importance, blender permutation importance, 모든 모델 `.pkl`, `metrics.json`, `report.md`를 `runs/<YYYYMMDD_HHMMSS>/` 하위에 저장

### 신뢰성 개선 (REPO_SUMMARY.md 반영)

| 권장 사항 | 구현 위치 |
|---|---|
| RepeatedKFold + 95% CI | `repeated_cv()` |
| Nested CV (튜닝 편향 제거) | `select_best_params()` (RF/GB inner GridSearchCV) |
| 80/20 holdout sanity check | `main()` 내 `holdout_idx_*` |
| Bootstrap CI on test metrics | `bootstrap_metric_ci()` |
| Null/permutation baselines | `predict_mean_baseline()`, `shuffled_target_baseline()` |
| Blender 가중치 over-fit 방지 | `select_blend_scheme_via_inner_cv()` |

### 주요 옵션

```
--dataset            학습 CSV (기본: properties_database_STAR_MISSE2_Filtered_nonx.csv)
--testset            평가 CSV (기본: test.csv) — 타깃 결측 행은 평가에서 자동 제외
--target_col         타깃 컬럼 이름
--id_col             재료 식별자 컬럼 (parity plot 라벨용)
--seed               난수 시드 (기본: 42)
--n_splits           RepeatedKFold split 수 (기본: 5)
--n_repeats          반복 횟수 (기본: 5) → 총 25 fold
--n_bootstrap        테스트셋 부트스트랩 반복 (기본: 2000)
--n_permutations     shuffled-target 반복 횟수 (기본: 30)
--holdout_frac       holdout 사니티 체크 비율 (기본: 0.2)
--feature_select_k   상위 k개 특성만 사용 (기본: None — 모두 사용)
--output_dir         산출 루트 (기본: runs)
```

## 핵심 모듈

### 1. 데이터 로딩 ([src/data.py](src/data.py))
- `load_dataset(data_path, target_col)` — UTF-8 BOM CSV를 읽어 numeric 비율 ≥ 90% 컬럼을 자동 추출하고, 타깃 결측 행을 제거해 `Dataset` 객체를 반환합니다.

### 2. 모델 레지스트리 ([src/models.py](src/models.py))
- `RidgeCV`, `LassoCV` — 자동 alpha 탐색
- `RandomForestRegressor`, `GradientBoostingRegressor` — 트리 앙상블
- `WeightedBlendRegressor` — 위 4개 모델의 RMSE 역수 가중 `VotingRegressor` 블렌드
- `random_search_space()` — RF/GB의 random-search 후보 그리드 제공

### 3. 학습/평가 파이프라인 ([src/train_eval.py](src/train_eval.py))
fold별 파이프라인은 다음과 같이 구성됩니다.

1. `SimpleImputer(strategy="median")` — 특성 결측값 보간
2. `StandardScaler()` — 평균 0, 분산 1 표준화
3. 회귀 모델
4. `TransformedTargetRegressor`로 `log10(y + ε)` 타깃 변환을 감싸 학습/추론. ε은 모든 타깃이 양수이면 0, 그렇지 않으면 `-min(y) + 0.1·min_positive`로 설정.

평가 전략:
- `KFold(n_splits=5, shuffle=True, random_state=seed)` — fold별 시드는 `seed + fold_id`
- 메트릭은 inverse-transform된 원래 단위에서 계산: **MAE**, **RMSE**, **R²** + fold별 표준편차
- 베이스라인 RMSE 상위 2개 모델만 random-search로 추가 튜닝(최대 12개 후보 + 기본 파라미터)

GB 단독 모드(`run_gradient_boosting_experiment`)는 `(n_estimators, learning_rate, max_depth, min_samples_leaf, subsample)` 격자를 모두 평가해 리더보드를 생성하고, 트리 importance와 fold별 permutation importance를 모두 산출합니다.

### 4. 시각화 ([src/viz.py](src/viz.py))
- `leaderboard_rmse.png` — 모델별 평균 CV RMSE 막대그래프
- `fold_variance.png` — fold별 RMSE 평균 ± 표준편차
- `parity_best_model.png`, `residuals_best_model.png` — 최고 모델의 OOF parity / 잔차도
- `feature_importance_top20.png` — RidgeCV 표준화 계수 절댓값 상위 20개

### 5. 추론 ([scripts/predict_erosion_yield.py](scripts/predict_erosion_yield.py))
저장된 `.pkl` 모델을 로드해 외부 CSV(예: `test.csv`)의 각 시료에 대해 침식률을 예측하고, 결합 CSV·시료별 개별 CSV·parity plot·메트릭 리포트를 출력합니다.

## 실행 방법

### 환경 준비

```powershell
pip install -r requirements.txt
```

### 표준 실행 (Makefile)

```powershell
# 두 데이터셋(baseline / x)에 대해 전체 실험 + 비교 리포트
make experiment

# RidgeCV 단독 실행 (계수 기반 피처 중요도 포함)
make ridge

# GradientBoosting 단독 + 그리드 서치
make gb

# 새너티 테스트
make test
```

### 직접 실행 (다른 모드)

```powershell
# 학습 + 테스트 평가를 한번에 (권장)
python scripts/train_and_evaluate.py `
    --dataset properties_database_STAR_MISSE2_Filtered_nonx.csv `
    --testset test.csv

# 데이터셋 선택 + 모델 모드 선택
python scripts/run_experiment.py --dataset both --model all

# 단일 데이터셋 GB 격자 탐색
python scripts/run_experiment.py --dataset x --model gb

# 모든 회귀 모델 학습 후 test.csv 즉시 예측
python scripts/train_and_predict_all_models.py `
    --data_path properties_database_STAR_MISSE2_Filtered_nonx.csv `
    --test_csv test.csv

# 저장된 .pkl로 추론
python scripts/predict_erosion_yield.py `
    --model_path runs/<timestamp>/baseline/model_ridgecv.pkl `
    --input_csv test.csv `
    --output_csv predictions/test_predictions.csv
```

주요 옵션 (`run_experiment.py`):
- `--target_col` — 타깃 컬럼 이름 (기본: `MISSE-2 erosion yield (cm^3/atom)`)
- `--seed` — 난수 시드 (기본: 42)
- `--n_splits` — KFold 분할 수 (기본: 5)
- `--feature_select_k` — 학습 fold 타깃과의 절대 상관 기준 상위 k개만 사용
- `--dataset {baseline,x,both}` — 학습 데이터 선택
- `--model {all,ridge_only,gb}` — 실행 모드
- `--no-tune` — 튜닝 없이 기본 하이퍼파라미터만 사용

## 출력 산출물 (참조용)

`runs/<timestamp>/<dataset>/` 하위에 생성됩니다.

| 산출물 | 설명 |
|---|---|
| `config.json` | 실행 설정·시드·전처리 메타데이터 |
| `metrics.json` | baseline/tuned 단계별 fold 메트릭 + 집계 |
| `oof_predictions.csv` | OOF 예측값 (원 단위 + log10 변환값) |
| `feature_summary.json` | 사용된 특성 목록 및 결측 통계 |
| `report.md` | 마크다운 리포트 (리더보드, 튜닝 결과, 그림 링크) |
| `comparison.md` | (multi-dataset 모드) baseline vs x 비교 요약 |
| `models/*.pkl`, `model_ridgecv.pkl`, `model_gradient_boosting.pkl` | 학습된 모델 직렬화 |
| `gb_search_results.csv`, `best_params.json` | (GB 모드) 격자 탐색 결과 |
| `feature_importance_*.csv`, `permutation_importance.csv` | 피처 중요도 |
| `plots/*.png` | 리더보드, fold variance, parity, 잔차, 피처 중요도 그림 |

## 테스트

```powershell
python -m pytest -q
```

`tests/test_sanity.py`는 데이터 로딩, 표준화 후 NaN 부재, `log10(y + ε)` 타깃 변환의 가역성, RidgeCV 계수 기반 리포트 렌더링 등의 기본 동작을 검증합니다.

## 참고 사항

- 이 데이터셋은 행 수가 매우 적어(소규모) fold split에 따른 분산이 큽니다. 권장 보강 사항(반복 CV, 중첩 CV, 홀드아웃 점검, 부트스트랩 신뢰구간, 셔플 타깃 베이스라인 등)은 [REPO_SUMMARY.md](REPO_SUMMARY.md)의 "Reliability improvements" 섹션을 참고하세요.
- 타깃 값이 매우 작으므로 raw RMSE 절댓값보다 R²와 parity 그림으로 모델 품질을 판단하는 편이 직관적입니다.
