# AO Prediction

저궤도 우주환경에서의 원자산소(AO, Atomic Oxygen)에 의한 고분자 재료의 침식률(erosion yield)을 예측하기 위한 회귀 머신러닝 파이프라인입니다. NASA MISSE-2 실험에서 측정된 `MISSE-2 erosion yield (cm^3/atom)` 값을 타깃으로, 고분자의 물리·화학적 특성으로부터 침식률을 추정합니다.

## 프로젝트 개요

- **타깃 변수**: `MISSE-2 erosion yield (cm^3/atom)` (10⁻²⁴ ~ 10⁻²⁵ cm³/atom 수준의 매우 작은 값)
- **특성(features)**: 밀도, 분자량, 반복단위 부피, 분자 파라미터, 인장 탄성률, 유전상수, 열전도도, 굴절률, 부피 저항, 산소 지수, 유리전이온도, 아웃가싱 손실률, 선팽창계수 등 고분자의 수치형 물성치
- **데이터 규모**: 약 39개의 학습 시료 + 7개의 라벨된 테스트 시료 = 최대 46개 × 10여 개의 수치형 특성 (소규모 데이터)
- **접근 방식**: 타깃 값의 스케일이 매우 작고 자릿수가 넓으므로 `log10(y + ε)` 변환을 적용하고, **Leave-One-Out 교차검증(LOOCV)** 으로 pooled OOF(out-of-fold) 성능을 평가. 헤드라인 지표는 **로그공간 R²**(모델이 실제로 학습되는 공간).

> **최근 업데이트 (2026-07)** — 소규모 데이터 신뢰성을 높이기 위해 `scripts/train_and_evaluate.py`의 기본 동작이 다음과 같이 바뀌었습니다. 자세한 내용은 아래 "권장 실행" 참고.
> 1. **차원 축소 (feature profile)** — 화학식이 있어야 계산 가능한 특성과 대수적으로 중복인 특성을 제거(`lean` 기본) → 조성·화학 미지 재료에도 적용 가능
> 2. **LOOCV** — 25-fold RepeatedKFold 대신 Leave-One-Out을 기본으로 하여 n≈46에서 더 안정적인 OOF 추정
> 3. **GPR 추가** — `GaussianProcessRegressor`(보정된 불확실성)가 `LassoCV`를 대체
> 4. **평가셋 확장 (merge testset)** — 라벨된 테스트 7개를 학습 풀에 병합해 46개로 LOOCV 평가(기본)
> 5. **추론 스크립트** — `scripts/predict.py`로 신규 재료 CSV(`application.csv`) 침식률 예측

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
│   ├── predict.py                    # ★ 저장된 VotingBlender로 신규 재료(application.csv) 추론
│   ├── experiment_loocv.py           # LOOCV 기반 모델/피처 스윕 탐색 하네스
│   ├── run_experiment.py             # 멀티 모델 + 튜닝 + 데이터셋 비교
│   ├── run_ridge.py                  # RidgeCV 단독 실행
│   ├── train_and_predict_all_models.py  # 모델별 학습 + test.csv 즉시 예측
│   └── predict_erosion_yield.py      # (레거시) 저장된 .pkl 로드 후 외부 CSV 추론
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

학습 CSV로 모델을 학습하고 테스트 CSV로 평가하는 전체 흐름을 단일 명령으로 수행합니다. 기본값은 **lean 피처 프로파일 + LOOCV + 테스트셋 병합**입니다.

```powershell
# Windows 콘솔의 인코딩 이슈(µ, ° 등) 회피를 위해 UTF-8 지정 권장
$env:PYTHONIOENCODING="utf-8"
python scripts/train_and_evaluate.py `
    --dataset properties_database_STAR_MISSE2_Filtered_nonx.csv `
    --testset test.csv
```

### 현재 최고 성능 (기본 = merged LOOCV / lean, 헤드라인 = pooled 로그공간 R²)

46개 풀 전체에 대한 **LOOCV pooled 로그공간 R²** (Section 2, 신뢰해야 할 대표 지표):

| 모델 | OOF RMSE | **OOF R² (log)** |
|---|---:|---:|
| **RandomForestRegressor** | 1.45e-24 | **0.67** |
| **VotingBlender** (equal) | 1.54e-24 | **0.61** |
| GaussianProcessRegressor | 1.62e-24 | 0.61 |
| GradientBoostingRegressor | 1.59e-24 | 0.59 |
| RidgeCV | 1.66e-24 | 0.26 |

Null 베이스라인은 R² ≈ −0.08(predict-mean), −0.71(shuffled-target). 기존 19개 특성 + 25-fold 설정에서 OOF R²가 0 부근이던 것에서, **차원 축소 + LOOCV + GPR/RF 조합으로 로그공간 R²를 0.6대로 끌어올렸습니다.** 선형 모델(Ridge, R²=0.26)만으로는 한계가 뚜렷한 것을 보면 이 문제는 본질적으로 비선형입니다.

> ⚠️ 리포트 Section 4(선형공간 R², 7개 행)와 Section 5(로그공간 R², 7개 행)는 표본이 7개뿐이라 통계적으로 불안정합니다(부트스트랩 CI가 매우 넓음). **비교·판단은 Section 2의 pooled 로그공간 R²로 하세요.**

수행 단계:

1. 학습 CSV 적재 → **피처 프로파일 적용**(`--feature_profile lean`: 화학·대수중복 특성 제거, 19→13) → Volume Resistivity 로그압축 → 상관 상위 `--feature_select_k`(기본 8)개 선택
2. **테스트셋 병합**(`--merge_testset`, 기본): 라벨된 테스트 7개를 학습 39개와 합쳐 46개 풀 구성. 각 테스트 행은 LOOCV OOF로 정직하게 채점
3. **Null/permutation baselines** — predict-mean & shuffled-target Ridge로 성능 하한선 설정
4. **LOOCV 교차검증**(`--cv_scheme loo`, 기본; `repeated`로 RepeatedKFold 선택 가능) + RF/GB의 **nested GridSearchCV** 튜닝. 헤드라인 R²는 pooled OOF를 로그공간에서 계산
5. **VotingBlender 가중치 후보**(`equal`, `inverse_log_rmse`, `slsqp`, `slsqp_l2`)를 OOF에서 생성 → **Nested CV + 1-SE 규칙**으로 스킴 자동 선택(테스트셋 미사용)
6. **80/20 holdout 점검** — 별도 단일 split으로 leakage/불일치 검출
7. 전체 풀로 최종 모델 재학습 → 테스트/외부 행 예측 + **부트스트랩 95% CI**
8. 산출물: parity plot(로그축, R²(log)·R²(lin) 병기), RidgeCV 계수, GB tree importance, blender permutation importance, 모든 모델 `.pkl`(sklearn 버전 기록), `metrics.json`, `report.md`를 `runs/<YYYYMMDD_HHMMSS>/` 하위에 저장

리포트(`report.md`) 구성: (1) Null 베이스라인 → (2) **LOOCV OOF 성능(로그공간 R², 헤드라인)** → (3) 80/20 holdout → (4) 외부셋 평가(선형 R²) → (5) **외부셋 평가(로그공간 R²)** → (6) 그림.

### 신뢰성 개선 (REPO_SUMMARY.md 반영)

| 권장 사항 | 구현 위치 |
|---|---|
| LOOCV pooled OOF (로그공간 R²) | `repeated_cv(cv_scheme="loo")`, `_pooled_oof_metrics()` |
| 차원 축소 (feature profile) | `apply_feature_profile()` (`CHEM_FEATURES`, `DERIVED_FEATURES`) |
| GPR 학습기 추가 | `build_base_estimator()` GPR 분기 |
| 평가셋 확장 (testset 병합) | `main()` 내 `merged`/`external_mask` |
| Nested CV (튜닝 편향 제거) | `select_best_params()` (RF/GB inner GridSearchCV) |
| 80/20 holdout sanity check | `main()` 내 `holdout_idx_*` |
| Bootstrap CI on test metrics | `bootstrap_metric_ci()` |
| Null/permutation baselines | `predict_mean_baseline()`, `shuffled_target_baseline()` |
| Blender 가중치 over-fit 방지 | `select_blend_scheme_via_inner_cv()` (1-SE 규칙) |

### 주요 옵션

```
--dataset            학습 CSV (기본: properties_database_STAR_MISSE2_Filtered_nonx.csv)
--testset            평가 CSV (기본: test.csv) — 타깃 결측 행은 평가에서 자동 제외
--target_col         타깃 컬럼 이름
--id_col             재료 식별자 컬럼 (parity plot 라벨용)
--feature_profile    lean | nochem | all (기본: lean)
                       lean   = 화학 3개 + 대수중복 3개 제거 (권장; 화학 미지 재료 대응)
                       nochem = 화학 3개만 제거
                       all    = 전체 특성 유지 (레거시)
--cv_scheme          loo | repeated (기본: loo) — LOOCV vs RepeatedKFold
--merge_testset      라벨된 테스트 행을 풀에 병합해 LOOCV 평가 (기본: 켜짐)
                       끄려면 --no-merge_testset (테스트 CSV를 완전 분리 held-out으로 유지)
--feature_select_k   상관 상위 k개 특성만 사용 (기본: 8; 0이면 전체)
--seed               난수 시드 (기본: 42)
--n_splits           RepeatedKFold split 수 (repeated 모드에서만; 기본: 5)
--n_repeats          반복 횟수 (repeated 모드에서만; 기본: 5)
--n_bootstrap        테스트셋 부트스트랩 반복 (기본: 2000)
--n_permutations     shuffled-target 반복 횟수 (기본: 30)
--holdout_frac       holdout 사니티 체크 비율 (기본: 0.2)
--device             cuda | cpu (기본: cpu) — XGBoost 트리 모델용
--output_dir         산출 루트 (기본: runs)
```

## 신규 재료 예측 — `scripts/predict.py`

학습 시 저장된 `VotingBlender.pkl`을 로드해, **화학·조성을 몰라도** 물성치만 있으면 신규 재료의 침식률을 예측합니다. 학습과 **동일한 전처리**(선택된 피처만 사용 + Volume Resistivity 로그압축 + 결측치는 학습 중앙값으로 대치)를 자동 재현합니다.

```powershell
$env:PYTHONIOENCODING="utf-8"
python scripts/predict.py --input application.csv
```

- 입력 CSV(`application.csv`)는 학습 CSV와 **동일한 열 이름**을 사용하고, 타깃 열은 **없어도 됩니다**. 모델이 쓰는 8개 물성 열만 있으면 되며, 일부가 없어도 학습 중앙값으로 대치되고 경고만 출력됩니다.
- `--model`을 생략하면 **가장 최근 run**의 모델을 자동 선택합니다. 특정 모델 고정: `--model runs\<timestamp>\models\VotingBlender.pkl`.
- 결과는 `application_predictions.csv`(블렌더 + 4개 base 모델 예측 열)로 저장됩니다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--input` | `application.csv` | 신규 재료 물성 CSV |
| `--model` | 최신 run 자동 | `VotingBlender.pkl` 또는 run 디렉터리 경로 |
| `--runs_dir` | `runs` | `--model` 생략 시 최신 run 탐색 위치 |
| `--output` | `<입력>_predictions.csv` | 결과 저장 경로 |
| `--id_col` | `Abbrev` | 출력 라벨 열 |

> ⚠️ **환경 일관성 주의** — pickle로 저장된 sklearn 모델은 **버전 간 호환되지 않습니다.** 학습과 예측은 반드시 **같은 파이썬/sklearn 환경**에서 실행하세요. 버전이 다르면 `SimpleImputer has no attribute '_fill_dtype'` 같은 오류가 납니다. `predict.py`는 저장된 `sklearn_version`과 현재 버전이 다르면 경고를 출력합니다. 오류 시 현재 환경에서 재학습 후 예측하면 해결됩니다.
>
> 기본(merged) 모델은 test.csv의 라벨 7개가 학습 풀에 포함되므로 그 7개를 다시 예측하면 in-sample(낙관적)입니다. 신물질 일반화를 보수적으로 보려면 `--no-merge_testset`로 학습한 run의 모델을 지정하세요.

## 핵심 모듈

### 1. 데이터 로딩 ([src/data.py](src/data.py))
- `load_dataset(data_path, target_col)` — UTF-8 BOM CSV를 읽어 numeric 비율 ≥ 90% 컬럼을 자동 추출하고, 타깃 결측 행을 제거해 `Dataset` 객체를 반환합니다.

### 2. 모델 레지스트리 ([src/models.py](src/models.py))
- `RidgeCV`, `LassoCV` — 자동 alpha 탐색
- `RandomForestRegressor`, `GradientBoostingRegressor` — 트리 앙상블
- `WeightedBlendRegressor` — 위 4개 모델의 RMSE 역수 가중 `VotingRegressor` 블렌드
- `random_search_space()` — RF/GB의 random-search 후보 그리드 제공

> 참고: `scripts/train_and_evaluate.py`(권장 파이프라인)는 이 레지스트리와 별개로 자체 base 모델 집합(`BASE_MODEL_NAMES`)을 씁니다 — **`RidgeCV`, `GaussianProcessRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`**. LOOCV 탐색에서 `LassoCV`가 `RidgeCV`와 중복되어 `GaussianProcessRegressor`로 대체되었습니다.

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
# 학습 + 테스트 평가를 한번에 (권장; 기본 = lean/LOOCV/merged)
python scripts/train_and_evaluate.py `
    --dataset properties_database_STAR_MISSE2_Filtered_nonx.csv `
    --testset test.csv

# 테스트 CSV를 완전 분리 held-out으로 유지 (신물질 일반화 보수적 추정)
python scripts/train_and_evaluate.py --no-merge_testset

# 저장된 VotingBlender로 신규 재료 추론 (권장)
python scripts/predict.py --input application.csv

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

- 이 데이터셋은 행 수가 매우 적어(소규모) fold split에 따른 분산이 큽니다. 그래서 `train_and_evaluate.py`는 **LOOCV(Leave-One-Out)** 를 기본으로 하여 가장 안정적인 pooled OOF 추정을 씁니다. 추가 보강 사항은 [REPO_SUMMARY.md](REPO_SUMMARY.md)의 "Reliability improvements" 섹션을 참고하세요.
- 타깃 값이 매우 작고 자릿수가 넓으므로 모델 품질은 **로그공간 R²**(리포트 Section 2)와 로그축 parity 그림으로 판단하세요. 선형공간 R²나 7개짜리 외부셋 R²는 표본이 작아 불안정합니다.
- 화학·조성 미지 재료에도 적용 가능하도록 화학식 기반 특성은 기본(`lean` 프로파일)에서 제외됩니다. 화학 특성을 포함하려면 `--feature_profile all`을 쓰세요.
- 학습·예측은 **동일한 파이썬/sklearn 환경**에서 실행하세요(pickle 모델은 버전 간 비호환).
