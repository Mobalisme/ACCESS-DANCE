# 표준 착석 행동 촬영 키트

교수님 최종 가이드의 필수 조건을 맞추기 위한 촬영·라벨링·데이터셋 생성 도구다.

- 클래스당 서로 다른 영상 5편 이상
- 영상 단위 학습·검증 분할
- 테스트 영상은 직접 촬영하고 학습·검증에 쓰지 않음

## 1. 촬영

- **사람:** 학습용 5명 이상, 검증용 1명, 테스트용 1~2명(본인 포함 가능). 한 사람은 한 분할에만 들어간다.
- **장소와 각도:** 의자나 휠체어에 앉아 상체 전체와 손이 화면에 들어오게 찍는다. 정면 1회는 기본이고, 가능하면 사선 45°로 1회 더 찍는다.
- **설정:** 30fps 이상, 가로 화면, 밝은 곳. 소매가 긴 옷은 손목이 가려지므로 피한다.
- **순서:** `shot_list.csv`의 순서대로 수행한다.
  - 각 동작을 약 5초 수행하고 2초 쉰다.
  - 한 사람 한 세션에 6~8분 정도 걸린다.
  - 불편하거나 수행하기 어려운 동작은 건너뛴다. 억지로 시키지 않는다.
- **시작 신호:** 촬영을 시작할 때 박수 한 번으로 시작점을 표시해 두면 나중에 구간을 찾기 쉽다. 이 박수는 Clap 라벨로 쓰지 않는다.
- **동의:** 출연자 동의를 받는다. 원본 영상은 GitHub에 올리지 않는다(가이드 요구사항).

## 2. 파일 이름 규칙

`P<사람번호>_S<세션번호>_<view>.mp4` — 예: `P03_S1_front.mp4`, `P03_S2_diag.mp4`

- 영상은 `final_project/data/capture_videos/`에 넣는다.
- 공개 영상은 `PUB_<출처약칭>_<번호>.mp4`로 이름을 붙이고, `source_url`을 반드시 기록한다.

## 3. 기록 파일

| 파일 | 내용 |
|---|---|
| `sessions.csv` | 영상 1개당 1행. person_id, view, source, consent, **split(train/val/test)**. `sessions_template.csv`를 복사해서 쓴다. |
| `annotations.csv` | 행동 구간 1개당 1행. video_file, action_name(`catalog_30.json` 철자 그대로), start_s, end_s, status=reviewed. `annotations_template.csv`를 복사해서 쓴다. |

**구간 표시 규칙**
- 베이스라인은 30프레임(약 1초) 미만 구간을 버린다.
- 반복 동작(Clap, Arm Circle, Head Nod 등)은 연속으로 수행한 전체를 1구간으로 표시한다.
- 방향이 있는 짝 동작(Arm Raise/Lower, Elbow Flex/Extend, Hand Open/Close)은 천천히 수행한 1회를 1구간으로 표시한다(`shot_list.csv`의 `annotate_as` 열 참고).
- 애매한 구간은 표시하지 않거나 status를 `review`로 둔다. `review` 구간은 학습에서 제외된다.

## 4. 처리 명령 (final_project 폴더에서)

```powershell
& 'C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe' standard_capture\capture_pipeline.py extract
& 'C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe' standard_capture\capture_pipeline.py audit
& 'C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe' standard_capture\capture_pipeline.py build --classes "Arm Raise" "Clap" "Side Lean"
```

- **extract:** 영상마다 MediaPipe Pose 3D(world) 키포인트를 추출해 `data/capture_keypoints/`에 저장한다. p1과 같은 형식이고, 이미 추출한 영상은 건너뛴다.
- **audit:** 구간을 자르고 `capture_audit.csv`를 만든다. 클래스별 서로 다른 영상 수, 출연자 수, 분할별 영상 수, 5편 충족 여부를 기록한다.
- **build:** 고른 클래스(3개 이상, 각 5편 이상)로 `data/dataset/X_train.npy` 등을 만든다.
  - 기존 `data/dataset`은 백업 폴더로 옮긴 뒤 만든다.
  - 분할은 `sessions.csv`의 split 열을 따른다. 사람 단위라서 같은 사람이 학습과 검증에 섞이지 않는다.
  - 테스트 구간은 `data/test_keypoints_capture/`로 복사한다.
- build가 끝나면 `scripts/p3_train_mlp.py`의 `ActionMLP(num_classes=3)` 숫자를 클래스 수로 바꾼 뒤 학습한다.

## 5. 주의
- 시간은 nominal fps가 아니라 각 프레임의 재생 시각(PTS)으로 맞춘다. 휴대폰 영상은 가변 프레임률인 경우가 있기 때문이다.
- 원본 `scripts/p2_create_dataset.py`는 클래스마다 무작위로 영상을 나눠서, 같은 사람이 학습과 검증에 함께 들어갈 수 있다. 이 키트는 사람 단위로 나눈다. 보고서에는 이 차이를 실험 1개로 기록할 수 있다.

## 6. 공개 영상 추가 (2026-12-09)
- `sessions.csv`에 `posture` 열(seated/standing)을 둔다. audit 결과에 착석 영상 수와 기립 영상 수가 따로 나온다.
- 공개 데이터의 출연자는 train/val에만 넣는다. test는 직접 촬영한 영상만 쓴다.
- **데이터 선정 원칙은 `DATA_POLICY.md`를 따른다.** 재활·임상 데이터는 학습에서 제외한다. 예외로 이미 받은 REHAB24-6은 관절 정답과 일반 팔 움직임에만 쓴다(`download_public_videos.py rehab24`).
- `utd_mhad_ingest.py <폴더>`: UTD-MHAD RGB 클립을 sessions/annotations에 등록한다.
  - 의미가 확실한 동작(a1·a2 Arm Sweep, a4 Clap, a6 Arm Cross)만 `reviewed`로 등록한다.
  - 애매한 동작(a3, a9, a10, a16, a18)은 `review`로 등록한다. 영상을 보고 확인한 뒤 바꿔야 학습에 들어간다.
- 같은 녹화를 여러 카메라로 동시에 찍은 경우(예: AIST++ 다중 카메라)는 sessions.csv의 `recording_id` 열에 같은 값을 넣는다. 그러면 영상 1편으로 센다.
