# ACCESS-DANCE HPM Field 실험 1

RGB 인물 크롭 한 장에서 좌우 어깨·팔꿈치·손목·골반 8점의 **2D 좌표**를 추정한다. 기존 자세 추정기 경로와 자체 RGB 모델 경로는 같은 수동 판독 좌표와 원본 픽셀 좌표계를 쓴다. 행동 분류용 30개 라벨과 V1~V4 결과는 별도 과제의 기존 자산이다.

## 가설과 연산

상체 동작에서 손목 후보가 여러 곳에 생기면, 손목의 국소 RGB 증거와 팔꿈치와의 투영 길이를 함께 만족하는 위치로 확률을 옮길 수 있다는 가설을 검증했다. 여기서 입자는 학습된 RGB 점수와 이동 가능한 좌표를 갖는 표본이다. 분자 결합에 대응하는 항은 관절 쌍의 2D 길이다. 실제 원자 물리 시뮬레이션이나 실측 깊이는 사용하지 않는다.

DSNT 원문과 구현의 `soft_argmax`를 대조했다. 구현은 정규화된 분포와 각 축의 좌표로 기댓값을 계산한다. 이 실험은 256개 영상 표본 위에서 그 계산을 시작하고, 이미지마다 표본 위치와 확률을 바꾼 뒤 좌표를 읽는다. [논문](https://arxiv.org/abs/1801.07372) · [저자 코드](https://github.com/anibali/dsntnn/blob/master/dsntnn/__init__.py)

EGNN 원문과 `coord_model`은 상대 위치 벡터에 학습된 간선 계수를 곱해 노드 좌표에 더한다. 여기서 구현한 `transfer_mass`는 그래프의 노드가 관절이 아니라 **한 관절의 대안 위치**다. 인접 관절의 예상 위치로 결합 적합도를 계산하고, 같은 관절의 후보 사이에서 확률을 보존하며 재분배한다. 영상 인코더의 회전 등변성이나 문헌 전체에서의 최초성을 가정하지 않는다. [논문](https://proceedings.mlr.press/v139/satorras21a.html) · [저자 코드](https://github.com/vgsatorras/egnn/blob/main/models/egnn_clean/egnn_clean.py)

RTMPose-m 경로는 프로젝트의 `infer_rtm`을 재사용한다. 17개 관절의 x/y SimCC 분포에서 축별 최댓값을 디코딩하고 8개 공통 관절을 선택한 뒤 원본 픽셀로 역변환한다. RTMPose 의사 라벨은 실사 학습·검증에만 사용했고 수동 판독은 최종 파일럿에만 사용했다. [논문과 공식 구현 안내](https://arxiv.org/abs/2303.07399)

| 단계 | 코드가 바뀌는 지점 | 검증할 효과 |
|---|---|---|
| Square | 고정된 16×16 정사각 격자에서 RGB 점수의 공간 기댓값 계산 | 추가 이동이 없는 기준 |
| Hexagonal | 같은 256개 표본을 정삼각 격자에 배치. 내부 표본당 등거리 이웃 6개 | 표본 배치 효과 |
| Particle | 영상 점수가 높은 주변 후보 쪽으로 표본별 최대 반 피치 이동 | 고정 격자 사이의 위치 표현 |
| Molecular | 훈련 쌍의 중앙 투영 길이로 후보의 결합 적합도를 구하고, 적합도가 더 높은 이웃에게 확률 일부 전달 | 국소 영상 증거와 팔의 구조가 일치하는 후보 강화 |
| Continuous | 각 이동 표본을 면적을 가진 2D 확률 커널로 확장. RGB 기울기로 기울어진 밀도의 1차 모멘트를 해석적으로 적분 | 셀 내부의 연속 위치 표현 |

송신 확률이 p, 각 유효 이웃의 양의 적합도 차가 g일 때 각 이웃에게 보내는 양은 `0.5 * p * g / (1 + sum(g))`다. 송신 쪽에서 뺀 값을 수신 쪽에 더한다. 연속 커널 내부의 축별 밀도는 `(1+s*u)/2`이며 u의 범위는 [-1,1]이다. 기댓값 `s/3`을 쓰므로 조밀한 미세 격자 없이 좌표를 계산한다. 모든 모델은 같은 직교 CNN에서 RGB 특징을 추출한다. 이번 Hexagonal 비교는 출력 공간의 표본 배치를 바꾸며, 과거 연구의 HexConv 전체망 실험은 원본에 별도로 보존했다.

## 학습과 분할

- 실사 영상은 `clip_001` 하나다. RTMPose 의사 라벨 178프레임 중 안무 그룹 `wave_2` 전체 24프레임을 검증에 배정했다. 나머지 154프레임으로 학습했다. 수동 판독은 별도 안무 그룹의 6프레임에서 어깨 12점, 팔꿈치 5점, 손목 3점을 채점했다. 골반의 수동 판독점은 없다.
- 5개 표현 모두 같은 RGB, 인물 박스, 125,560개 학습 파라미터, 시드 416·417·418, 시드별 초기 가중치와 배치 순서를 썼다. 각 모델을 CPU에서 14에포크 학습했다. AdamW 학습률 0.002, 배치 16, 확률밀도와 좌표의 결합 손실을 사용했다. 검증 의사 라벨까지의 신뢰도 가중 거리로 체크포인트를 골랐다.
- 합성 실험은 별도 초기화부터 다시 학습했다. 배우 0·1의 48프레임으로 학습하고 배우 2의 24프레임으로 모델을 선택했다. 학습에 없던 배우 3의 Arm Cross·Arm Circle 8프레임에서 보이는 46점을 채점했다. 배우와 동작이 함께 바뀌므로 각각의 효과를 분리할 수 없다.
- PCK@0.20은 원본 픽셀 오차가 그 프레임 정답 어깨 너비의 20% 이내인 점의 비율이다. 합성에서는 가려진 어깨도 생성기의 기하학 좌표로 너비를 계산할 수 있다. 채점 대상은 보이는 점이다. 같은 점들을 세 번 평가했으므로 시드 반복을 추가 표본으로 세지 않는다.

## 실행 결과와 버전별 판단

| 표현 | 실사 적중 수 / 20점 (시드 순) | 실사 평균 오차 px | 합성 적중 수 / 46점 (시드 순) | 합성 평균 오차 px |
|---|---|---:|---|---:|
| Square | 13, 13, 14 | 24.50 | 26, 26, 26 | 13.29 |
| Hexagonal | 11, 13, 12 | 24.96 | 28, 25, 26 | 12.95 |
| Particle | 11, 11, 12 | 26.13 | 26, 26, 26 | 13.53 |
| Molecular | 10, 11, 13 | 25.44 | 26, 25, 26 | 13.47 |
| Continuous | 10, 6, 13 | 26.64 | 25, 26, 26 | 13.47 |

| 단계 | 관측된 오차·실패 | 다음에 분리해서 검증할 요인 |
|---|---|---|
| Square | 실사 전체 오차는 가장 낮지만 손목 평균이 52.49px | 손목 고해상도 영역 추가가 같은 전체 예산에서 유리한지 비교 |
| Hexagonal | 합성 평균 오차는 가장 낮고 실사는 Square보다 0.46px 컸다 | 경계 표본 위치와 격자 위상을 바꾸어 배치 효과 분리 |
| Particle | 실사 Hexagonal 대비 1.17px 증가 | 이동 반경을 줄이는 대조군과, 전경 밖 이동률 측정 |
| Molecular | Particle 대비 손목 오차 51.90→48.77px, 전체 오차 26.13→25.44px. 실사 적중 수 개선은 시드마다 달랐다 | 가림과 원근에 따른 투영 길이 변화를 조건으로 사용. 결합별 제거 실험 |
| Continuous | 실사 적중 수가 6~13점으로 변동. 현재 커널이 부정확한 후보를 복구한다는 근거가 부족하다 | 커널 반경·기울기와 다봉 분포의 평균 좌표가 끼치는 영향 분리 |

훈련 평균 자세만 반환하면 실사에서 8/20점, 35.67px였다. 검증에서 24개 RGB와 정답의 짝을 순환 이동해 어긋나게 하자 모든 체크포인트의 평균 정규화 거리가 0.048~0.060만큼 커졌다. 영상 입력은 실제 예측에 기여했다. 손목 수동 판독점은 3개뿐이다. 위의 개선 요인들은 측정된 실패를 설명할 후보이며 인과관계를 확인하려면 별도 대조 실험이 필요하다.

## 기존 자세 추정기와 깊이

동일한 6개 원본 프레임에서 MediaPipe와 RTMPose-m을 다시 실행했다. 두 모델의 관절별 추정 좌표로 동일 가중 평균과 학습 구간의 투영 뼈 길이 중앙값·편차로 가중한 결합을 비교했다. 학습 시드가 있는 자체 모델과 사전학습 완료된 모델은 같은 평가점에서 비교하되 학습 데이터 규모는 다르다.

| 기존 추정기 경로 | 적중 수 / 20점 | 평균 오차 px |
|---|---:|---:|
| MediaPipe, 동일 인물 크롭 | 17 | 12.88 |
| RTMPose-m | 18 | 9.92 |
| 두 추정기 단순 평균 | 19 | 10.67 |
| 뼈 길이 적합도 가중 결합 | 19 | 10.34 |

두 결합 방식의 적중 수는 같고 RTMPose 단독의 평균 픽셀 오차가 가장 낮다. 실사 영상에서 검증한 범위는 2D다. 합성에서는 예측 xy를 깊이 영상에 대입해 표면 깊이와 실제 관절 z의 차이를 계산했다. 배경 픽셀은 결측으로 따로 센다. 모델·시드 평균으로 46점 중 약 37~39점에서 깊이를 읽었고, 모델별 유효점 평균 절대오차는 약 0.112~0.116m였다. 이것은 표면 샘플링 오차이며 RGB에서 3D 관절을 예측하는 모델의 정확도로 사용할 수 없다. 정답 xy에서 읽은 표면 오차도 같은 CSV에 들어 있다.

## 재현

PowerShell의 시작 위치는 `C:\Users\smsmv\ACCESS-DANCE\final_project`이다. 출력 경로는 새 이름을 쓴다. 제공된 실행 기록은 `runs/pilot_v1`, `runs/synthetic_v1`, `runs/estimator_v1`에서 확인할 수 있다.

```powershell
conda activate mnist
$field = 'research_foundation/hpm_field'
$study = 'research_foundation/inmeoreo2/HPM-Pose-Study'
python -B "$field/test_field.py" -v
python -B "$field/experiment.py" "$field/runs/pilot_repeat"
python -B "$field/diagnostics.py" "$field/runs/pilot_repeat" "$field/runs/pilot_repeat/diagnostics"
python -B "$field/synthetic_check.py" "$field/runs/synthetic_repeat"
python -B "$field/predict.py" "$field/runs/pilot_v1/molecular_416.pt" "$study/data/rgb/02328.png"
```

기존 추정기 실행에는 OpenCV, MediaPipe 0.10.21, ONNX Runtime 1.22.1이 필요하다. Windows에서는 `conda activate ai_ml_final`로 해당 환경의 `Library/bin`도 PATH에 포함한다. 검증에 사용한 Windows용 ONNX Runtime은 프로젝트 내부 `.runtime`에도 준비했다. 다른 PC에서는 해당 환경에 `onnxruntime==1.22.1`을 설치할 수 있다. 모델 파일은 `models/rtmpose-m.onnx`에 있고, 스크립트가 읽을 때 연구 원본의 SHA-256과 대조한다.

```powershell
conda activate ai_ml_final
python -B "$field/estimators.py" "$field/runs/baselines_repeat/live.csv" --onnx "$field/models/rtmpose-m.onnx"
conda activate mnist
python -B "$field/compare_estimators.py" "$field/runs/baselines_repeat/live.csv" "$field/runs/baselines_repeat/comparison"
```

`config.json`은 코드·데이터 지문과 설정, `split.csv`는 개별 프레임 배정, `*_history.csv`는 에포크별 손실과 검증 거리, `*.pt`는 검증에서 선택한 가중치다. `pilot_joints.csv`와 `joint_depth.csv`로 각 평가점의 결과를 다시 계산할 수 있다. 기존 저장소 규칙은 `*.pt`를 Git에서 제외하므로 체크포인트는 로컬에 있다.
