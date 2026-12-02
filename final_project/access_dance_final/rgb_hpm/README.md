# RGB HPM 개발 실험 재현

이 버전은 이전 HPM-Net과 49구간 실험의 코드 및 결과에 의존한다. 프로젝트의 `access_dance_final/rgb_hpm/`에서 실행할 필요는 없으며, 명령은 `final_project/` 기준이다. 임시 작업 폴더는 기존에 없는 이름으로 정한다. 각 결과 폴더는 재실행 시 별도 이름을 사용한다.

## 입력 및 모형

- 원본 영상은 개발용 `seated_choreo.mp4` 한 편이다. 현재 PC에서는 `C:\Users\smsmv\AI_ML_UnityProject\AI_ML_Python_Final\final_project\data\raw_videos\seated_choreo.mp4`에 있어 그 위치에서 읽었다. 분석 후 Git 복제본에 영상을 복사하지 않았다.
- OpenCV로 RGB 프레임을 순서대로 읽는다. 추적에 쓰는 Crop은 저장된 MediaPipe 2D 어깨 중심을 기준으로 하며 보이는 팔꿈치·손목을 포함하도록 구간 내 범위를 넓힌다. 좌표 분류 실험은 기존 원본 3D를 그대로 입력받는다. 3개 경로 비교의 Skeleton은 원본 3D·프레임 변화·가시성과 재추출 2D를, Geometry는 직접 관절 관계와 몸통 좌표·각속도를 사용한다.
- 영상 경로는 [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)의 ImageNet 가중치를 쓰고 layer2까지 고정한다. 양쪽 격자의 입력은 이 RGB 특징과 같은 Crop에서 얻은 깊이 값이다. [Depth Anything V2 Small 공식 가중치](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/main)는 단안의 상대 깊이 점수를 제공한다. 구현 소스는 [공식 코드의 a561b849 리비전](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf)을 사용했다.
- 동일 셀 면적, 같은 양선형 보간, 같은 원형 비교 영역을 적용했다. Square9는 3×3 이웃, Square7은 중앙과 상하좌우 및 대각선 한 쌍, Hex7은 중앙과 등거리 여섯 이웃에 학습 가중치를 둔다. Square1·Hex1은 이웃을 쓰지 않고 셀 중심만 읽는 재표본화 대조다. 각 격자의 유효 셀 개수와 학습 파라미터는 `visual/results.json`에 있다. 공유 사각형 ResNet stem 이후의 격자 연산을 비교한다.
- 깊이 값은 Crop의 5·95백분위로 정규화한다. Depth Slicing은 0·0.5·1의 세 상대 깊이 중심에 삼각 형태의 연속 가중치로 사상한다. 예시 그림은 가중치가 가장 큰 층을 표시한다. 연속 깊이 분류와 절대 거리 복원은 서로 다른 평가 문제다.
- 세 경로는 49구간에서 각각 같은 6개 프레임을 읽는다. 기본 시간 모델은 GRU이며, Hex7 시간 평균 대조는 시간 집계 방식과 파라미터 수가 다르다. 결합은 단독 경로 로그 확률의 고정 평균과 공동 학습 특징 연결을 각각 사용한다.

## 실행 순서

이전 49구간 보고서에서 사용했던 Python 3.10의 `mnist` 환경(NumPy, Torch, torchvision, Matplotlib)과 `ai_ml_final` 환경(OpenCV)을 사용했다. 공개 가중치와 소스는 별도 경로에 둔다. 체크포인트는 가중치 전용 모드로 읽는다.

```powershell
$repo = (Resolve-Path .).Path
$tool = Join-Path $repo 'access_dance_final/rgb_hpm'
$run = Join-Path $repo 'access_dance_final/work/rgb_hpm_rerun'
$video = 'C:\Users\smsmv\AI_ML_UnityProject\AI_ML_Python_Final\final_project\data\raw_videos\seated_choreo.mp4'
$models = 'C:\path\to\model-cache'

conda activate ai_ml_final
python -B "$tool/decode_frames.py" --video $video --out "$run/rgb"

conda activate mnist
python -B "$tool/pose_followup.py" --out "$run/pose"
python -B "$tool/direction_audit.py" --rgb "$run/rgb/aligned_rgb.npz" --pose-results "$run/pose" --out "$run/direction"
python -B "$tool/encode_video.py" --rgb "$run/rgb/aligned_rgb.npz" --out "$run/encoded" --resnet "$models/resnet18-f37072fd.pth" --depth-module "$models/Depth-Anything-V2-main" --depth-weights "$models/depth_anything_v2_vits.pth" --opencv-site "$env:USERPROFILE/miniconda3/envs/ai_ml_final/Lib/site-packages"
python -B "$tool/depth_audit.py" --rgb "$run/rgb/aligned_rgb.npz" --depth "$run/encoded/video_features.npz" --out "$run/depth"
python -B "$tool/train_visual.py" --rgb "$run/rgb/aligned_rgb.npz" --encoded "$run/encoded/video_features.npz" --out "$run/visual"
python -B "$tool/render_evidence.py" --rgb "$run/rgb/aligned_rgb.npz" --depth "$run/encoded/video_features.npz" --pose "$run/pose" --direction "$run/direction" --visual "$run/visual" --out "$run/figures"
python -B "$tool/plot_summary.py" --pose "$run/pose" --visual "$run/visual" --out "$run/figures"
```

공식 ResNet 파일 주소는 [PyTorch 다운로드](https://download.pytorch.org/models/resnet18-f37072fd.pth)다. `depth_anything_v2_vits.pth`는 위 Small 체크포인트 저장소에서 받는다. 작업 캐시는 Git에 추가하지 않는다.
