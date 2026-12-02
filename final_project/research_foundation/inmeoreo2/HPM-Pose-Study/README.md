# ACCESS DANCE · HPM-Pose

실제 착석 안무 RGB에서 양쪽 어깨·팔꿈치·손목·골반 8점의 위치를 추정하는 PyTorch 연구 모듈이다. 기존 프로젝트 기준 커밋은 `4a3d456d85dba38cec2e6c2adfd880b0a91d3510`이다. 원본 프로젝트를 입력 경로로 받아 새 출력 폴더에 기록한다. 파일럿 보고서는 `ACCESS_DANCE_HPM_Pose_Report.html`을 연다.

## 학습한 모델로 한 장 추론하기

이 폴더에서 PyTorch와 Pillow, NumPy가 설치된 Python으로 실행한다. 배포본에는 실제 파일럿의 letterbox RGB 예시를 포함한다. 별도 설치된 torchvision은 전이학습 모델을 열 때 사용한다.

```powershell
python -B infer.py runs/hex/epoch_014.pt data/rgb/02328.png my_hex_result
```

`my_hex_result/xy.json`은 입력 크롭의 픽셀 좌표, `heatmap_logits.npy`는 관절별 32×32 로짓이다. `evaluated/coordinates.csv`에는 원본 영상 좌표가 있다. 같은 프레임의 공간 확률은 `evaluated/heatmaps`에 NPZ로 저장했다. RGB에서 좌표까지의 추론에 MediaPipe와 RTMPose의 import 또는 실행은 필요하지 않다. 검출기는 원본 프레임에서 공연자 상자를 얻을 때만 사용한다.

## 전체 실험을 재실행하기

Windows의 `ai_ml_final`과 `mnist` Conda 환경 및 이전 실험의 공개 모델을 사용한다. 원본에서 `access_dance_final`, `analysis`, `research_foundation`을 포함하는 폴더가 `-Project`이다. `-OrtDirectory`는 onnxruntime 패키지를 **포함하는 상위 폴더**다. 다음은 위치 인자의 예이다.

```powershell
.\reproduce.ps1 -Project 'C:\Users\smsmv\ACCESS-DANCE\final_project' -Video 'D:\data\seated_choreo.mp4' -Teacher 'D:\models\end2end.onnx' -Detector 'D:\models\maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth' -ResNet18 'D:\models\resnet18-f37072fd.pth' -OrtDirectory 'D:\models\ort' -Output 'D:\experiments\hpm_pose_replay'
```

새 출력 위치에 전용 venv를 만들고 설치된 CPU PyTorch를 읽는다. 재현 설정은 Python 3.10.22, PyTorch 2.14.1+cpu, torchvision 0.29.2+cpu, NumPy 2.2.6, Pillow 12.3.0이다. 전처리에는 NumPy 1.26.4, OpenCV 4.11.0, MediaPipe 0.10.21, ONNX Runtime 1.22.1을 사용했다. 새 GPU 환경에서 `train.py --device cuda`를 지정할 수 있으며 이 연구의 성능 자료는 CPU 측정이다.

## 관절 데이터 계약

| 필드 | 의미 |
|---|---|
| joint_order | 좌·우 어깨, 좌·우 팔꿈치, 좌·우 손목, 좌·우 골반 순서. 좌우는 인물 기준 |
| recording, group, segment, frame | 녹화, 시간대, 행동 구간, 0부터 시작하는 원본 프레임 번호 |
| image, source_size, box | manifest 기준 상대 RGB 경로, 원본 W×H, 원본의 xyxy 인물 상자 |
| source_from_input | 2×3 아핀 행렬. 원본 xy = A × 입력 xy + t. x는 오른쪽, y는 아래 |
| joints | 8개 항목. x/y는 원본 픽셀. 좌표가 미확정이면 JSON null |
| state, confidence | visible·pseudo인 관절만 손실에 반영한다. occluded·uncertain·unreviewed·크롭 밖은 가중치 0 |
| split, label_source | 이번 실제 학습은 train/rtmpose_pseudo, 육안 평가는 pilot/visual_pilot. 별도 수동 교정 학습은 train/manual_corrected, 독립 평가는 independent_test/manual_independent로 표기할 수 있다. 샘플링 시 녹화·인물·안무 단위 분할을 별도 보증해야 한다 |
| 합성 전용 | synthetic_geometry 출처와 별도 manifest. joints_camera_m, camera, mask, depth_m, actor, choreography를 추가. 정사영 3D 축은 X 오른쪽, Y 아래, Z 전방. 깊이는 m 단위 전면 표면, 배경은 NaN |

RTMPose SimCC 출력의 관절 점수를 [0,1]로 제한하여 손실 가중치로 사용했다. 원점수도 보존했다. 이 점수와 가림은 다른 변수다. 실제 학습 프레임의 개별 가림 여부는 사람이 확인하지 않았다. 기존 육안 기준점과 합성 관절을 서로 다른 파일로 관리한다.

## 산출물

| 위치 | 내용 |
|---|---|
| prepare.py, dataset.py, pose.py | 인물 크롭, 주석 포맷, Gaussian target과 손실, Square/Hex/보간 대조군/전이학습 구현 |
| runs, runs_417, runs_418 | 시드 416·417·418별 첫·마지막 가중치, 학습 손실, 전체 파라미터 이름·형상, 경사 크기, CPU 시간과 파일 크기 |
| track_a_replay | 기존 비교 코드 재실행 결과. MediaPipe archive는 저장된 좌표, 동일 크롭 MediaPipe와 RTMPose는 재추론 |
| evaluated, evaluated_417, evaluated_418 | 같은 원본 기준점의 좌표·거리·PCK, 관절별 확률 맵, 대표 프레임 시각화 |
| action | 49개 행동 구간의 고정 6시점 2D 좌표, 학습·평가 분할, 분류 예측과 클래스별 precision·recall. 기존 GRU와 MLP를 2D 입력으로 재학습한 실행 |
| diagnostics | 상위 3개 국소 최대 후보, 격자 양자화 하한, 3×3 서브픽셀 디코더와 합성 평가 |
| synthetic, synthetic_run, UnityPilot | 단순 착석 마네킹의 RGB·정답 좌표·카메라·깊이·마스크·장면 기하, 별도 합성 학습, Unity용 미리보기 임포터 |

원본 영상과 외부 배포 가중치의 전체 파일은 기존 다운로드 위치를 이용한다. 논문·수업 발표에 쓸 때는 실제 영상의 이용 조건과 참여자 동의를 해당 자료 단위로 확인한다.
