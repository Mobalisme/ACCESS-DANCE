# ACCESS DANCE HPM-Pose 비교 도구

현재 폴더의 도구는 2D 자세 추정 파일럿을 재현한다. 기존 행동 분류 입력과 결과는 기존 경로에서 계속 사용한다. 명령은 `final_project` 기준이고, `$work`는 새로운 로컬 작업 폴더다.

입력 모델은 [공식 OpenMMLab RTMPose-m COCO 17점 ONNX](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip)와 [Mask R-CNN ResNet-50 FPN COCO](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth)다. ONNX 배포 패키지의 `pipeline.json`에 기록된 RGB 정규화, 크롭 배율과 SimCC 간격을 사용했다. 압축 안의 `end2end.onnx`는 SHA-256 `5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c`였다. 모델 및 패키지 캐시와 원본 프레임 묶음은 로컬 작업 위치에 둔다.

```powershell
$tool = 'access_dance_final/hpm_pose'
$work = 'access_dance_final/work/hpm_pose_rerun'
$report = 'access_dance_final/report/hpm_pose_pilot'
$video = 'C:/Users/smsmv/AI_ML_UnityProject/AI_ML_Python_Final/final_project/data/raw_videos/seated_choreo.mp4'
$provenance = 'access_dance_final/report/rgb_hpm_development/provenance/rgb_manifest.json'
$rtm = 'C:/path/to/end2end.onnx'
$detector = 'C:/path/to/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'

conda activate ai_ml_final
python -B "$tool/capture_frames.py" --video $video --provenance $provenance --out "$work/frames.npz"

conda activate mnist
python -B "$tool/find_subject.py" --frames "$work/frames.npz" --weights $detector --out "$work/boxes.npz"

conda activate ai_ml_final
python -B -m pip install --no-deps --target "$work/ort" onnxruntime==1.22.1
$env:PYTHONPATH = (Resolve-Path -LiteralPath "$work/ort").Path
python -B "$tool/compare_pose.py" --frames "$work/frames.npz" --boxes "$work/boxes.npz" --model $rtm --reference "$report/reference_2d.csv" --out "$work/results"
```

`joints_2d.csv`는 원본 픽셀 좌표계에서 `frame`, `segment`, `action`, `model`, `joint`, `x_px`, `y_px`, `native_score`를 기록한다. 좌우는 출연자 기준이다. 모델 점수의 정의가 서로 다르므로 일반화된 가시성 임계값으로 사용하지 않는다. `reference_state`는 모델 점수와 별개인 육안 기록이다. 3D를 연결하는 단계에서는 영상 픽셀 좌표와 얼굴·골반 기준 등 3D 좌표계의 메타데이터를 별도로 보관한다.
