# ACCESS DANCE · 3D Motion Data Post-Processing

휠체어 댄스 영상의 상체 안무를 분석하기 위한 과제 코드입니다. 교수님 프로젝트의 `p1_create_raw_keypoints.py`, `p1_2_post_processing.py`, `utils/viser_test.py`를 읽어 실행합니다. 기본 프로젝트 위치는 `C:\Users\smsmv\AI_ML_UnityProject\AI_ML_Python_Final\final_project`입니다. 다른 위치는 `--course`로 지정합니다.

## 실행

VS Code에서 교수님 Python 프로젝트나 이 폴더를 엽니다. `ai_ml_final` 환경의 Python 3.10으로 실행합니다. 해당 환경의 기본 의존성 외에 `scipy`, `matplotlib`가 필요하며, 원본 관절 시각화에는 `viser`가 필요합니다.

```powershell
conda activate ai_ml_final
python .\access_dance.py run .\side_reach.mp4 --source '원본 영상 URL 또는 제작자 출처' --out .\side_reach_run
python .\access_dance.py view .\side_reach_run\comparison.npz
```

`side_reach.mp4`를 분석에 사용할 수 있는 영상 파일 경로로 바꿉니다. 동일 출력을 덮어쓰지 않도록 실행할 때마다 새 `--out` 폴더를 지정합니다. 원본 전체를 추출하면서 비교 구간만 좁히려면 `--start-frame`과 `--end-frame`을 사용합니다. 시작 프레임은 0부터 세고, 종료 프레임은 범위에서 제외합니다. `--frame`으로 영상과 스켈레톤을 나란히 표시할 프레임을 선택합니다. 기본값은 발끝 기준 높이 변화가 큰 프레임을 검토 후보로 고릅니다. 선정된 프레임은 원본 영상에서 직접 확인한 뒤 해석합니다.

Viser 창의 슬라이더는 검출된 포즈를 표시하며 원본 프레임 번호를 함께 보여줍니다. 예를 들어 포즈가 누락되면 원본 프레임 번호에 간격이 생깁니다. 분석 시간값은 원본 프레임 번호를 동영상의 명목 FPS로 나눈 근사값입니다.

| 출력 | 내용 |
|---|---|
| `raw_keypoints.npz` | 교수님 추출기가 저장한 원본. `frame, landmark, x, y, z, visibility` 보존 |
| `comparison.npz` | A~E 좌표, 분석 구간의 원본 프레임 번호, 가시성 및 정규화에 사용한 어깨 너비 |
| `frame_quality.csv` | 발끝 가시성, 보정 기준 높이, 어깨 중심 높이 전후, 0으로 제한된 관절 개수 |
| `same_frame.png` | 원본 영상과 A·B·E의 같은 프레임. E 패널은 원본 어깨 위치 및 스케일에 다시 맞춰 관절 모양 비교에 사용 |
| `motion_comparison.png` | 발끝 가시성, 어깨 높이, 어깨 기준 손목 높이와 궤적, 팔 위쪽 길이 추정값 |
| `measurements.json` | 관절 길이 변동계수, 손목 이동거리, 연속 프레임에서의 손목 스텝 변화, 데이터 수와 실험 설정 |

## 비교 조건

| 조건 | 처리 |
|---|---|
| A | MediaPipe 원본 33관절 |
| B | 제공 함수 그대로 실행. 매 프레임 더 낮은 발끝(31·32번)을 기준으로 Y좌표를 옮기고 음수를 0으로 제한 |
| C | B에 Savitzky–Golay 필터 적용 |
| D | 매 프레임 양쪽 어깨의 중점을 빼고, 양쪽 어깨가 잘 보이는 프레임에서 구한 3D 어깨 너비 중앙값으로 나눔 |
| E | D에 Savitzky–Golay 필터 적용 |

필터는 기본 창 크기 5프레임과 2차 다항식을 사용합니다. 가시성 0.5 이상인 연속 관측 구간에만 적용하며, 짧은 구간에는 가능한 홀수 창을 사용합니다. 누락 프레임과 낮은 가시성 구간을 가로질러 값을 채우지 않습니다. D·E의 좌표는 무차원 값입니다. 길이와 궤적을 같은 단위로 그릴 때는 해당 클립의 어깨 너비를 다시 곱합니다. 서로 다른 출연자 비교에는 D·E의 무차원 궤적이나 관절 각도를 사용합니다.

발끝 가시성은 가림이 의심되는 프레임을 찾는 신호입니다. 발판과 실제 가림은 원본 프레임에서 확인합니다. 관절 길이의 변동과 손목 이동량은 추정된 좌표의 안정성을 설명하며, 기준 3D 모션 캡처 없이 절대 정확도로 해석할 수 없습니다. 스무딩 이후에는 손목이 도달하는 지점과 방향 전환이 원본 영상에 맞게 남는지 함께 확인합니다. 사람 간 비교에는 동일 동작이 보이는 독립 클립을 각각 분석하고, 출연자와 카메라 조건의 차이를 기록합니다.

## 보고서와 기말 프로젝트

원본 템플릿 본문 2~5쪽을 사용합니다. 2쪽에 출처와 원본 데이터에서 확인한 문제, 3쪽에 A~E 처리 방법, 4쪽에 동일 프레임 스켈레톤, 5쪽에 측정 그래프와 결과 해석을 넣습니다. 원본 영상과 관절 좌표가 확보되면 그때 확인된 내용으로 채웁니다.

수집 라벨 후보는 Arm Raise, Arm Lower, Side Reach, Forward Reach, Arm Cross, Arm Circle, Arm Swing, Arm Wave, Clap, Torso Twist, Side Lean, Neutral / Other입니다. 최종 수집에서는 각 클립의 원본 영상 ID, 출연자, 시간 범위, 주동작을 기록합니다. 기말 Baseline MLP는 로컬 제공 코드 기준 30프레임 × 99개 특성을 펼쳐 `2970 → 128 → 64 → 클래스 수`로 분류하며, 현재 학습 코드의 출력은 세 클래스로 설정되어 있습니다.
