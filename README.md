# ACCESS DANCE — 착석 댄스 상체 동작 인식

AI & Machine Learning 기말 프로젝트. 앉아서 추는 춤의 상체 동작 4가지(**Clap / Arm Cross / Arm Raise / Neutral**)를
MediaPipe 3D 관절에서 분류한다. 제공된 베이스라인 MLP와, 입력을 바꾼 최종 모델을 같은 데이터·같은 분할에서 비교한다.

- 학습·검증: 직접 촬영한 착석 영상 20편(클래스당 서로 다른 영상 5편), 영상 단위 5겹 분할
- 테스트: 다른 세션에서 직접 촬영한 150초 연속 영상 2편(착석, 기립). 학습·검증에 쓰지 않았다
- 원본 영상과 데모 영상은 이 레포에 없다. 관절 좌표(`.npz`)와 라벨(`labels.csv`)만 있다

## 1. Python 버전과 설치

Python 3.10.

```bash
pip install -r requirements.txt
```

아래 명령은 모두 `final_project/` 폴더에서 실행한다. 학습과 평가는 CPU로 돌아간다(각 몇 분 이내).

```bash
cd final_project
```

## 2. 학습 명령

```bash
python final_pipeline/s2_compare.py                                                   # 검증 비교: 베이스라인 대 입력·구조 변경 (E-S1~S5)
python final_pipeline/s2_compare.py --models rel hpmrel --span 1.0 --margin 1.0 --tag cv_span_1.0   # 창 길이 실험 (E-S6)
python final_pipeline/s2_compare.py --models rel hpmrel --span 2.0 --margin 1.0 --tag cv_span_2.0
python final_pipeline/s3_train.py                                                     # 테스트할 모델 학습 → final_pipeline/models/*.pth
```

## 3. 데모 실행 방법

```bash
python final_pipeline/s4_test.py     # 테스트 영상(관절)에서 0.5초마다 예측, 채점, 혼동 행렬, 타임라인 → results_final/test/
python final_pipeline/s5_demo.py     # 테스트 영상 위에 예측 라벨·확신도·정답 여부를 그린 MP4 → results_final/demo/
```

`s4_test.py`는 레포에 있는 관절 파일과 저장된 모델만으로 실행된다.
`s5_demo.py`는 원본 테스트 영상(`data/own_recordings/20261220_B/B04_test_seated_t1.mp4`)이 있어야 한다. 영상은 레포에 없다.

## 4. 결과 요약

창 단위 정확도. 검증 = 묶음 A의 영상 단위 5겹, 테스트 = 묶음 B(처음 보는 영상).

| 모델 | 입력 | 검증 | 착석 테스트 (구간 / 창) | 기립 테스트 (구간 / 창) |
|---|---|---|---|---|
| 베이스라인 (제공 ActionMLP) | 원좌표 33관절, 30프레임 | 65.2% | 3/16 · 26.0% | 10/16 · 51.0% |
| **최종** (같은 MLP 형태) | 관계 특징 46차원, 2초 창 | 90.0% | 14/16 · 76.9% | 15/16 · 95.2% |
| HPM-Rel (비교용) | 몸통 기준 13관절, 2초 창 | 90.5% | 14/16 · 88.5% | 16/16 · 94.2% |

- 최종 모델은 테스트를 열기 전에 검증 결과만으로 정했다. 테스트에서는 HPM-Rel이 더 높았지만 바꾸지 않았다.
- 가장 자주 헷갈린 쌍은 Arm Cross → Clap이다(착석 테스트 24개 창 중 11개).
- 클래스 밖 동작(Side Reach, Arm Wave, Torso Twist)은 모두 네 클래스 중 하나로 불린다.
- 한 사람이 한 방에서 찍은 데이터다. 다른 사람에 대한 성능은 확인하지 못했다.

자세한 수치와 그림은 `final_project/results_final/`에, 실험 과정은 보고서에 있다.

## 재실행 순서

`s1 → s2 → s3 → s4 → s5`

| 단계 | 스크립트 | 하는 일 | 제공 코드와의 대응 |
|---|---|---|---|
| s1 | `final_pipeline/s1_extract.py` | 영상 → MediaPipe 3D 관절 + 라벨 (**영상 필요**) | p1 |
| — | `final_pipeline/common.py` | 창 자르기, 입력 만들기, 모델 | p1_2, p2 |
| s2 | `final_pipeline/s2_compare.py` | 영상 단위 5겹 검증 비교 | p3 |
| s3 | `final_pipeline/s3_train.py` | 모델 학습·저장 | p3 |
| s4 | `final_pipeline/s4_test.py` | 테스트 채점, 혼동 행렬 | p4 |
| s5 | `final_pipeline/s5_demo.py` | 데모 영상 (**영상 필요**) | p4 |

영상이 없으면 s1과 s5는 건너뛰고 `s2 → s3 → s4`만 실행하면 된다. 관절 파일은 `final_project/data/own_keypoints/`에 들어 있다.

저장된 모델(`final_pipeline/models/`)로 `s4_test.py`를 실행하면 보고서와 같은 숫자가 나온다
(Python 3.10.22 · torch 2.8.0 · numpy 1.26.4와 Python 3.13 · torch 2.16 · numpy 2.5에서 예측이 일치함을 확인).
`s2`·`s3`로 다시 학습하면 torch 버전에 따라 소수점 수준의 차이가 날 수 있다.

## 폴더

```
final_project/
  final_pipeline/        최종 파이프라인 (s1~s5, common.py, models/)
  data/own_keypoints/    직접 촬영 영상의 관절(.npz)과 라벨(labels.csv): 20261220_A = 학습·검증, 20261220_B = 테스트
  results_final/         검증(cv*)·테스트(test) 결과, 혼동 행렬, 타임라인
  scripts/               제공된 p1~p4 (베이스라인 ActionMLP는 p3_train_mlp.py)
  standard_capture/      공개 기립 데이터(UTD-MHAD) 사전 실험 E-A, E-B의 코드와 결과
  research_foundation/   독자 관절 추정 모델 연구와 실험 기록(EXPERIMENTS_20261209.md)
```

## 데이터 출처

- 직접 촬영: 본인, 2026-12-20, 웹캠. 촬영 도구는 `research_foundation/data_rebuild/own_capture.py`
- 사전 실험에만 사용: UTD-MHAD (https://personal.utdallas.edu/~kehtar/UTD-MHAD.html)
