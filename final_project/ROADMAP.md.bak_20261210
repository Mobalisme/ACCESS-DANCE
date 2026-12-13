# ACCESS DANCE 로드맵 — 2026-12-09 (오후 갱신: 8·9·10절 추가)

## 1. 목표

| 층위 | 목표 |
|---|---|
| 사회적 | 하체 사용이 제한된 사람도 K-pop 안무를 배우고 즐길 수 있게 한다. |
| 서비스 | 서서 추는 안무 영상을 넣으면 앉아서 출 수 있는 안무로 바꿔 보여주고, 따라 하는 사람의 동작을 피드백한다. |
| 기술 | 안무를 "동작 단위"로 분해해 읽는다(무엇을, 어느 부위로, 언제부터 언제까지, 어느 방향으로, 얼마나 크게). 하체 동작은 상체 대체 동작으로 바꾼다. |
| 이번 학기 | 착석 상체 동작 인식(3클래스 이상)을 완성하고, 베이스라인 대 개선 모델을 비교한다. |

변환 서비스 전체는 이번 학기 범위가 아니다. 이번 학기에는 그 첫 단계인 **"착석 안무에서 상체 동작을 읽어낸다"**를 증명한다.

## 2. 두 트랙

```
Track A (기존 AI로 완성)                     Track B (자체 모델 연구)
MediaPipe / RTMPose 관절                      HPM-Pose, HPM-Net, Hexagonal, Depth Slicing,
→ 교수님 베이스라인 MLP                       Particle, Molecular, 새 수식
→ 개선(시간 정규화 창 + 관계 특징)                │
→ 기말 제출 → 안무 분석 → 변환 → 앱              │ 같은 실제 정답 데이터와 같은 평가기
                 ▲                                 ▼
                 └──── 효과가 숫자로 증명된 구성요소만 이식 ────┘
```

- 두 트랙은 서로를 기다리지 않는다. A는 기한이 있고, B는 기한이 없다.
- 이식의 증거가 이미 하나 나왔다. HPM-Net Path 3의 관계 특징은 E-A5에서 Clap↔Cross 혼동을 0으로 만들었다. 이것이 A의 "개선 모델"로 들어간다.
- B의 자세 추정(Square 등)은 현재 UIW PCK@0.1 19.3%로, RTMPose 93.1%보다 한참 낮다. 그래서 A에는 아직 넣지 않는다. 같은 평가기로 계속 비교하고, 데이터 양을 늘리는 실험(E-P5)을 이어간다.

## 3. 최종적으로 안무에서 뽑아야 할 정보

| 항목 | 예 | 이번 학기 |
|---|---|---|
| 동작 | Clap, Arm Cross, Arm Raise | ○ 분류 |
| 부위 | 왼팔 / 오른팔 / 양팔 / 몸통 | △ 관계 특징으로 일부 |
| 시작·끝 | 3531–3533 프레임 | △ 중심 기준 창. 경계 검출은 다음 단계 |
| 방향 | 위 / 앞 / 옆 / 교차 | △ 몸 기준 좌표로 계산 가능 |
| 관절 변화 | 팔꿈치 각도 40°→170° | △ 특징값으로 이미 계산됨 |
| 강도·크기 | 손 이동 거리 / 어깨너비 | △ |
| 동시 동작 | 팔 들기 + 몸통 기울기 | × 다중 라벨 단계 |
| 불확실성 | Unknown / 확신도 | ○ E-T1: softmax 확신도는 쓸 수 없음을 확인함 |

## 4. 데이터

| 유형 | 내용 | 용도 | 상태 |
|---|---|---|---|
| A 단일 동작 | 동작 하나를 약 5초 반복(shot_list.csv) | 학습·평가(교수님 요건) | 착석 촬영 필요 |
| B 연속 동작 | 동작 3~5개를 속도를 바꿔 이어서 | 짧은 동작, 전이, 경계 | 촬영 필요 |
| C 실제 안무 | 음악에 맞춘 착석 안무 | 최종 시연, 실패 사례 | Sit Down AJ 1개(개발용) |
| 공개 기립 | UTD-MHAD 3클래스 128클립 | 사전 학습, 비교 | 완료 |
| 공개 관절 정답 | COCO, UIW | Track B 평가 | 완료(E-P5 대기) |

규칙
- 영상은 저장소에 넣지 않는다. 키포인트만 넣는다.
- 나눌 때는 사람 단위로 나눈다.
- Sit Down AJ 49개 구간은 이미 들여다봤으므로 개발 데이터다. 최종 성능은 새 사람의 착석 영상으로 보고한다.

## 5. 평가 지표

| 지표 | 왜 |
|---|---|
| LOSO 정확도·매크로 F1·혼동행렬 | 교수님 요건이자 기본 비교 |
| 클래스별 재현율 | Arm Cross처럼 적은 클래스가 묻히지 않게 |
| 짧은 동작 재현율(0.5초 미만) | 실제 안무의 중앙값이 0.4초 |
| 미지원 동작 오검출률 | E-T1에서 41개 중 40개를 Clap이라 부름 |
| 착석 새 사람 성능 | 최종 숫자 |
| 시작·끝 오차, 구간 IoU, 전이 오류 | 경계 검출 단계(다음 학기) |

## 6. 지금까지 확인된 사실 (E-A4·E-A5·E-T1)

1. 짧은 창 자체는 문제가 아니다. 같은 중심에서 0.2~1초는 모두 97~98%였다. 문제는 30프레임 고정 창이 짧은 구간을 **버리는 것**이다(착석 49개 중 48개). 그러므로 실제 시간 기준 정규화 창으로 해결한다.
2. 신체 기준 좌표와 관계 특징은 Clap↔Arm Cross 혼동을 없앤다(기립 기준).
3. 기립에서 학습한 모델은 착석에서 무너진다. 착석 입력을 거의 모두 Clap으로 부른다. 따라서 **착석 촬영이 최우선**이다.
4. softmax 확신도로는 미지원 동작을 거를 수 없다. Neutral/Unknown 클래스가 필요하다.

## 7. 12월 13일(일) 23:59까지

| 날짜 | 할 일 | 누가 |
|---|---|---|
| 12/9(수)~10(목) | 착석 A형 촬영. 최소 클래스당 5개 영상, 3명 이상이면 LOSO 가능. Clap / Arm Cross / Arm Raise + Neutral | 사용자 |
| 12/10~11 | 추출 → 감사 → 베이스라인(p2/p3 그대로) 대 개선(정규화 창 + 관계 특징) 착석 LOSO | Claude가 명령 준비, PC에서 실행 |
| 12/11 | 시험 영상(새 사람 또는 새 세션) 1~3분 시연. 모든 클래스와 실패 장면 1개 이상 포함 | 사용자 촬영 |
| 12/12 | PPT 20장 이하 PDF, README, requirements.txt | 함께 |
| 12/13 | 검토 후 커밋·푸시·Public 전환, E-class에 MP4 업로드 | 사용자 |

기말 이후 Track B 연구는 계속한다. 순서는 E-P5, 다중 라벨, 경계 검출, 변환 규칙 순이다.

## 8. Track B 연구 구조 (자체 AI)

| 영역 | 질문 | 지금 상태 |
|---|---|---|
| 01 이미지 이해 | RGB 정보를 어떻게 나누고 비교하는가 | E-V1: 정사각/육각/차이 연산/적응 샘플링 비교 코드 준비. PC GPU 실행 대기 |
| 02 공간 이해 | 정보가 어떤 격자와 관계로 존재하는가 | E-V1의 B(이웃 수 통제)와 C(진짜 육각 격자)로 격자 효과를 분리 |
| 03 신체 이해 | 이미지에서 신체 부위와 관절을 어떻게 발견하는가 | 후보 존재율과 선택률을 분리 측정. 신체 부위 학습(H)은 DensePose 주석 필요 |
| 04 움직임 이해 | 시간 변화에서 행동과 춤을 어떻게 읽는가 | **HPM-Rel이 효과 증명**(E-B2·B4): 7클래스 96.0%, 원좌표 66.7%. 잡음·반전·템포에도 강함 |

원칙
- 연산을 하나씩 같은 조건에서 검증한다. 효과가 있는 것만 다음 단계로 넘긴다.
- 기존 연구(ST-GCN, Relation Network, HexaConv, Deformable Conv)와 우리 연산을 문서에서 구분한다.
- 효과가 없으면 버린다. 예: 동적 게이트는 정확도 이득이 없었다(E-B2). 쌍 게이트로 "중요 관계 읽어내기"도 아직 실패했다(E-B5).

## 9. 착석 촬영(12/10~11) 후 바로 돌릴 순서

PowerShell에서 `cd C:\Users\smsmv\ACCESS-DANCE\final_project`, conda env `ai_ml_final`.

1. 영상을 `data\capture_videos\`에 넣고 `standard_capture\sessions.csv`에 한 줄씩 적는다. person_id와 split을 적는다(test는 새 사람 또는 새 세션).
2. `python standard_capture\capture_pipeline.py extract` → 관절 추출
3. 영상마다 후보를 뽑는다:
   `python standard_capture\action_candidates.py --keypoints data\capture_keypoints\<이름>.npz --video-id <이름> --person P01 --out standard_capture\results\E-C1_candidates\<이름>.csv`
4. 검수 클립을 만든다:
   `python standard_capture\make_review_clips.py --video data\capture_videos\<이름>.mp4 --candidates <3의 csv> --out data\review_clips\<이름>`
   → `review_sheet.csv`의 accepted_labels를 채운다. 확인된 것을 `annotations.csv`에 status=reviewed로 옮긴다.
5. `python standard_capture\capture_pipeline.py audit` → 클래스별 영상 5편 조건 확인
6. `python standard_capture\capture_pipeline.py build --classes Clap "Arm Cross" "Arm Raise" Neutral` → 교수님 베이스라인 데이터. 이후 p3 학습은 그대로 한다.
7. `python standard_capture\compare_models.py --classes Clap "Arm Cross" "Arm Raise" Neutral --tag E-S1_seated`
   → 같은 구간·같은 분할에서 비교한다:
   - 베이스라인(30프레임 창)
   - 중심 창
   - 몸통 좌표
   - 관계 특징
   - HPM-Rel
   - 반전 증강

   짧은 동작 재현율과 클래스별 재현율도 함께 나온다.

## 10. 오늘 밤 PC GPU 실행 (Track B, 기말에 영향 없음)

```powershell
cd C:\Users\smsmv\ACCESS-DANCE\final_project\research_foundation\data_rebuild
$env:PYTHONUTF8='1'
$env:Path="C:\Users\smsmv\miniconda3\envs\ai_ml_final\Library\bin;"+$env:Path
& C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe -B rgb_operator_study.py work\run_20261209_123058_346\pose work\opstudy_20261209 --steps 3000 --seeds 416 417
```

- E-P5(5000장)가 끝났다면 그 run의 `pose` 폴더를 첫 번째 인자로 쓴다.
- 결과는 `work\opstudy_20261209\operator_results.json`과 `diag_*.png`에 저장된다.
