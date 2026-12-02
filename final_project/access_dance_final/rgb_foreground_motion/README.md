# RGB 배경 제거·프레임 간 움직임 비교 재현

이 실험은 기존 `final_project/access_dance_final/rgb_hpm`의 RGB 인코더, 공간 모델, GRU, 학습 코드와 기존 49구간을 사용한다. 명령은 `final_project`에서 실행한다. 작업 폴더는 새 경로를 사용한다.

- `aligned_rgb.npz`, `rgb_manifest.json`, `video_features.npz`, `encode_manifest.json`은 [이전 RGB 실험](../rgb_hpm/README.md)의 로컬 캐시다. 연속성 확인을 위해 기존 RGB 인코더 출력만 읽는다. 이 실험에 상대 깊이 값은 전달하지 않는다.
- 사전학습 체크포인트는 [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth)과 [Mask R-CNN ResNet-50 FPN](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth)이다. 영상과 캐시 및 모델 가중치는 로컬 작업 폴더에 둔다. 프로젝트 결과에는 사용한 파일의 SHA-256과 입력 검수 기록을 보관한다.

```powershell
$tool = 'access_dance_final/rgb_foreground_motion'
$work = 'access_dance_final/work/rgb_ablation_rerun'
$prior = 'C:/path/to/previous/rgb_hpm_cache'
$weights = 'C:/path/to/local/checkpoints'
$video = 'C:/Users/smsmv/AI_ML_UnityProject/AI_ML_Python_Final/final_project/data/raw_videos/seated_choreo.mp4'

conda activate ai_ml_final
python -B "$tool/prepare_inputs.py" --video $video --rgb "$prior/rgb/aligned_rgb.npz" --manifest "$prior/rgb/rgb_manifest.json" --out "$work/motion"

conda activate mnist
python -B "$tool/segment_foreground.py" --rgb "$prior/rgb/aligned_rgb.npz" --frames "$work/motion/full_frames.npz" --weights "$weights/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth" --out "$work/foreground"
python -B "$tool/run_ablation.py" --rgb "$prior/rgb/aligned_rgb.npz" --encoded "$prior/encoded/video_features.npz" --masked-dir "$work/foreground" --motion-dir "$work/motion" --resnet "$weights/resnet18-f37072fd.pth" --out "$work/results"
python -B "$tool/render_inputs.py" --rgb "$prior/rgb/aligned_rgb.npz" --masked "$work/foreground/masked_rgb.npz" --motion "$work/motion/adjacent_motion.npz" --out "$work/results/priority_inputs.png"
```

`paired_comparison.csv`에는 정확도·Macro F1 변화와 각 구간에서 정오답이 바뀐 횟수가 기록된다. `priority_predictions.csv`는 Forward Reach와 Arm Cross의 모든 시드·구간별 정답과 예측이다. 실행 코드는 기준 RGB 예측 490개와 분할표를 이전 실험과 대조한다.
