# HPM-Net 공간 연산 프로토타입

영상에서 취한 RGB 색 표본, MediaPipe 2D 관절, 가시도, 초기 XYZ를 사용했다. 학습 가능한 육각 연산, 깊이층을 이용한 입자 생성, 후보 사이의 학습 가능한 메시지 전달을 하나의 PyTorch 모델에 연결했다. 최종 출력은 보정된 3D 좌표와 GRU의 행동 분류 로짓이다.

## 코드와 연산

| 파일·함수 | 입력 및 수식 | 출력 |
|---|---|---|
| `video_input.py::prepare` | 25 fps 영상을 기존 MediaPipe 추출 결과와 프레임 번호로 정렬. 어깨 중심과 너비 기준으로 RGB 표본 204개를 보간 | 구간당 12시점의 RGB, 2D, 초기 XYZ, 가시도. 교수님 보정 전후의 A/B 좌표 |
| `hpm_model.py::SpatialGrid` | 셀 중심 `d(q+r/2, √3·r/2)`. 점유 면적을 사각 셀과 같게 하도록 `d = pitch·√(2/√3)`. 유클리드 최근접 중심에 RGB와 관절을 누적 | 121셀, `평균 RGB + 가시도 합 + 가시도×Z 합 + 관절 수` |
| `CellConvolution` | `GELU(Σₖ mₖ·Xₖ·Wₖ + b)`. 육각은 중앙과 등거리 6방향, 사각은 3×3. 경계와 비어 있는 셀을 마스킹 | 실제 육각 입력 `[4,12,121,6]`, 가중치 `[7,6,16]`, bias `[16]`, 특징 맵 `[4,12,121,16]` |
| `AdaptiveParticles` | 각 관절의 육각 특징, 관절 ID, 시간, 초기 Z, Z 변화량, 가시도, 깊이층 오프셋을 MLP에 전달. `XYZₖ = XYZ초기 + bounded_offsetₖ + (0,0,zₖ)`. 가시도·엔트로피·속도에 따라 활성 후보 3/5/7개 | 전체 후보 `[4,12,8,7,3]`. 점수, 활성 마스크, 셀 ID, 후보별 특징 |
| `MolecularConvolution` | 실제 신체 연결, 손목 대칭 연결, 이전/다음 시점의 같은 관절을 연결. 상대 XYZ·거리·단위 방향·각도 코사인·속도차·후보군 평균/분산·엣지 종류·시간차로 관계 MLP 계산. `w = sigmoid(affinity) × softmax(affinity + log(prior))`. 이웃 특징을 가중합 | 프레임당 방향성 엣지 34개의 관계 가중치 `[4,12,34,7,7]`과 후보 점수 수정값 |
| `HPMNet.forward` | 활성 입자에서 점수를 정규화하고 XYZ 기대값을 계산. 보정 좌표, 변화량, 후보 특징, 마스크 평균 풀링을 GRU에 입력 | XYZ `[4,12,8,3]` 및 행동 로짓 `[4,6]` |
| `train_hpm.py` | `CrossEntropy + 3·SmoothL1(XYZ; β=.15)`. AdamW, 10 epochs, 학습 시드 11·29·47 | A–G 개별 지표, 혼동행렬, 비교 그래프, B/C/G 체크포인트 |

층 오프셋은 7개이고, 최초 좌표에 더하는 학습 오프셋은 각 축에서 제한한다. 깊이 기대값은 이산 가설의 가중합이다. 현재 면적이나 부피를 연속 적분하지 않는다. 초기 XYZ는 후보 중심과 잔차 기준으로 남겨 둔다. Hard top-k 후보의 개수와 선택 인덱스에는 미분이 전달되지 않는다. 남은 후보의 점수·위치·관계·GRU는 역전파로 학습된다. 모델은 앞뒤 시점을 참조하므로 현재 출력은 오프라인 처리다.

## 검증과 실험

1. `test_hpm.py`의 수치 테스트 3개를 통과했다. 수작업 7탭 참조, 경계·결측 마스크, 6이웃 거리, 사각 3×3 PyTorch Conv2d 참조를 대조했다. 육각 단위 테스트에서 gradient L2 = 2.737293, SGD 가중치 변화 L2 = 0.273729였다.
2. 연결 테스트에서 육각·입자 위치·관계·GRU 파라미터의 gradient L2가 각각 0.13797 / 0.01403 / 0.01083 / 0.36601이었다. 육각 가중치 한 원소를 고정 모델에서 1.0 올리면 입자 XYZ 최대 변화 0.00220, Molecular 점수 0.01617, 보정 XYZ 0.46623, 분류 로짓 0.02414가 관측됐다. 관계 bias만 바꾼 경우에는 후보 위치가 그대로이고 출력 XYZ가 달라졌다. 10 epoch 학습 뒤 시드 11 G의 육각/입자 위치/관계/GRU 가중치 변화 L2는 1.924 / 0.716 / 1.810 / 5.054였다.
3. 합성 72개로 학습하고 다른 시드로 생성한 36개로 평가했다. 같은 36개 자세에 깊이 부호 교란을 적용하여 동일한 장면의 손목을 또 평가했다. 정답 단위 환산은 어깨 너비 31 cm를 가정한다. A는 수업의 Flatten → 128 → 64 구조를 재현했다. 비교용 입력에서 공통 8관절을 30프레임으로 재표본화하고 33관절 배열의 미사용 슬롯을 0으로 채웠다. A는 교수님 방식의 관절 입력만 사용한다. B–G는 동일한 RGB·초기 XYZ·2D·가시도 표본과 학습 조건을 사용한다. 사각/육각 래스터의 샘플링 및 모델 파라미터 수 차이가 있으므로 B/C 및 F/G를 토폴로지 하나만 바꾼 실험으로 과해석하지 않는다.

| 구조 | 표준 Z MAE (cm) | 부호 교란 손목 Z MAE (cm) | 합성 행동 정확도 |
|---|---:|---:|---:|
| A 수업 MLP | 3.77 | 26.81 | 89.8% |
| B Square | 3.76 | 26.58 | 97.2% |
| C Hex | 3.72 | 26.68 | 95.4% |
| D Hex + Particle | 6.27 | 26.41 | 91.7% |
| E Particle + Molecular | 6.28 | 26.20 | 92.6% |
| F Square + Particle + Molecular | 6.10 | 28.25 | 92.6% |
| G Hex + Particle + Molecular | 4.75 | 25.13 | 91.7% |

수치는 세 시드 평균이다. 시드별 수치, 모델 크기, 손실 비교를 위한 정답 모션 생성 조건과 혼동행렬은 출력 JSON과 CSV에서 확인할 수 있다. 소규모 표본의 수치 비교다.

### 깊이 후보가 충분한가

이전 고정 비용 실험의 I와 J를 같은 합성 팔 궤적으로 재실행했다. 전완 길이와 XY를 정확히 준 시뮬레이션에서는 두 방식 모두 평가 가능한 매 프레임에 실제 깊이와 1 cm 이내인 후보가 있었다. 그런데 비용으로 고른 평균 오차는 I 3.03 cm, J 3.19 cm였다. 이 조건에서는 후보를 늘려도 후보 자체의 정확도가 개선되지 않고, 고정 비용이 더 틀린 후보를 고를 여지가 생겼다.

학습형 G의 시드 11에서는 정답을 미리 안다는 가정으로 활성 후보 중 최적 Z를 선택하면 표준 MAE가 2.59 cm, 교란 손목 MAE가 8.23 cm였다. 실제 모델의 4.72 cm 및 25.76 cm와 차이가 컸다. 반면 활성 후보를 7개 모두 허용한 최적 선택은 2.56 cm 및 8.20 cm였다. 사용 가능한 후보 수를 늘리는 효과보다 후보를 구분하는 점수의 개선 여지가 컸다. 이 최적 선택 수치는 진단용이며 실제 모델 정확도가 아니다.

### 실제 휠체어 영상

Pexels 8527465의 한 영상에서 서로 떨어진 Side Lean 4구간을 실행했고 그중 1구간에서 영상 판독과 일치했다. f155–172는 Arm Wave 0.363, f205–222는 Arm Wave 0.407, f375–392는 Side Lean 0.503, f545–562는 Arm Wave 0.384였다. 이 점수는 softmax 출력이다. 384개 관절×시점에서 활성 후보 3/5/7개가 각각 349/33/2회 나왔다. 같은 영상에 대한 판단이므로 4구간을 독립 영상 4편으로 집계하지 않는다. 촬영 영상에 정답 3D가 없어서 보정 정확도를 산출하지 않았다.

`HPM_Interactive_3D.html`의 프레임은 동일 시간에 정렬된 모델 텐서에서 생성된다. 정면·측면·사선과 드래그 회전을 지원한다. 오른쪽 보기에서 입자 관계, 전후 스켈레톤, 3D 관절 궤적, 교수님의 발끝 높이 보정을 고를 수 있다. 이 네 구간에서 교수님 보정에 따른 어깨 높이 이동의 중앙값은 약 65.8 cm다. 후보와 연결 점수 원본은 `wheelchair_intermediates.npz`에 있다. 영상 파일의 자막은 G 모델의 실제 출력으로 생성했다.

### 실제 데이터 범위

새 모델의 합성 라벨은 Forward Reach, Arm Cross, Arm Circle, Arm Wave, Torso Twist, Side Lean이다. 기존 의자 영상과 분류 실험은 초기 데이터 및 기준선으로 남는다. 여섯 라벨의 실제 독립 영상 수집과 다중 클래스 일반화 평가는 남아 있다. 휠체어 자세 자료 후보로 [WheelPose/UIW](https://hilab-open-source.github.io/wheelpose/)와 [SAFER-Activities](https://safer-activities.github.io/)를 검토했다. 전자는 휠체어 사용자 자세 추정 실험, 후자는 일상 행동과 낙상 중심이므로, 원하는 동작별 구간과 독립 촬영 단위를 검토하고 별도 주석을 달아야 한다.

## 다시 실행하기

ZIP의 최상위 폴더에서 실행한다. 기존 결과는 `output`에 있다. 다시 실행할 때는 새 `replay` 폴더에 저장한다. 이 실험의 원본 프레임은 [Pexels 8527465 / cottonbro studio](https://www.pexels.com/video/person-on-a-wheelchair-dancing-8527465/)이다. 실제 데이터 입력 파일에는 기존 MediaPipe 2D·XYZ 추출값과 동기화한 RGB 표본이 포함되어 있다.

```powershell
$torch = "$env:USERPROFILE\miniconda3\envs\mnist\python.exe"
$vision = "$env:USERPROFILE\miniconda3\envs\ai_ml_final\python.exe"
$env:PATH = "$env:USERPROFILE\miniconda3\envs\mnist\Library\bin;" + $env:PATH
& $torch .\test_hpm.py
& $torch .\train_hpm.py --out .\replay
& $torch .\plot_comparison.py .\replay
& $torch .\diagnose_depth.py --checkpoint .\replay\model_G.pt --legacy .\baseline\access_dance_02_postprocess.py --out .\replay\depth_diagnostics.json
& $torch .\inspect_hpm.py --checkpoint .\replay\model_G.pt --source .\output\wheelchair_windows.npz --out .\replay
& $vision .\video_input.py overlay --video .\input\wheelchair_input.mp4 --source .\replay\wheelchair_predictions.json --out .\replay\HPM_Prediction_Demo.mp4
```

새 영상에서 `prepare`를 실행할 때는 동일 영상에서 생성한 `comparison.npz`와 `image_landmarks.npz`를 `--source` 폴더에 둔다. 현재 원본에 맞춘 네 구간은 `video_input.py`의 WINDOWS에 있다.
