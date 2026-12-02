# ACCESS DANCE | 영상에 표시한 행동 예측
## 무엇을 확인할 수 있나
4개 학습 라벨은 00 Arm Raise(팔 올리기), 01 Arm Lower(팔 내리기), 02 Side Reach(옆으로 뻗기), 08 Side Lean(몸통 기울이기)다. 세부 동작 정의와 구간 경계는 reviewed_segments.csv에 있다. .pt 안의 출력 인덱스 0·1·2·3은 이 네 라벨 순서다.

학습에는 Sit Down AJ 영상 한 편에서 판독한 4·4·2·3개 구간을 사용했다. 휠체어 출연자가 등장하는 cottonbro studio의 Pexels 영상(8527465)은 학습에 포함하지 않았다. actions/wheel_review.csv의 10구간은 학습하기 앞서 보조자가 영상을 보고 판독한 Side Lean이다. 독립 전문가 주석은 확보하지 않았다. 같은 영상이 반복되고 한 클래스만 판독했으므로 10구간 일치율로 전체 분류 성능을 추정할 수 없다. Week 10 40쪽의 각 클래스 독립 영상 10편 이상 요건은 아직 충족하지 못했다.

## VS Code PowerShell에서 결과 확인
이 ZIP을 새 폴더에 풀고 ZIP 최상위(README와 scripts·actions·datasets가 함께 있는 폴더)를 VS Code에서 연다. 교수님 수업 파일을 수정할 필요가 없다. 아래 명령은 압축 해제한 폴더에서 실행한다.
```powershell
$vision = "$env:USERPROFILE\miniconda3\envs\ai_ml_final\python.exe"
$torch = "$env:USERPROFILE\miniconda3\envs\mnist\python.exe"
& $vision .\scripts\access_dance_03_compare.py .\actions --action-summary
```
행마다 학습 구간을 하나씩 제외한 결과와 별도 휠체어 영상의 Side Lean 판독 결과를 출력한다. 두 영상의 좌표를 다시 준비하려면 다음 명령을 실행한다.
```powershell
& $vision .\scripts\access_dance_02_postprocess.py .\datasets\chair --spatial-study
& $vision .\scripts\access_dance_02_postprocess.py .\datasets\wheelchair --spatial-study
```
좌표를 준비한 뒤, 저장된 가중치로 시간별 예측을 다시 계산한다. 앞의 명령에서 만든 $torch와 $vision 변수를 사용한다.
```powershell
& $torch .\scripts\access_dance_02_postprocess.py .\datasets\wheelchair --predict-actions .\actions\action_mlp.pt --output .\actions\predictions.json
& $torch .\scripts\access_dance_02_postprocess.py .\datasets\wheelchair --predict-actions .\actions\action_mlp_motion.pt --output .\actions\predictions_motion.json
& $vision .\scripts\access_dance_03_compare.py .\datasets\wheelchair --action-demo .\actions --video .\inputs\wheelchair_input.mp4 --image-landmarks .\datasets\wheelchair\image_landmarks.npz --labels .\actions\wheel_review.csv
```
결과 영상은 actions/ACCESS_DANCE_Predictions.mp4에 생긴다. 재생 시 현재 프레임을 포함하는 창 중 중심이 가장 가까운 창에 해당하는 예측을 보여 준다. 마지막에 완전한 창이 없는 프레임에는 상태가 표시된다. Visual reference는 해당 창의 영상 판독, Unreviewed는 참조가 없는 창, PRED는 변화량 모델의 최다 점수 클래스다. POSE 및 MOTION의 숫자는 각 모델의 최대 softmax 값이다. 시드 11 데모에는 두 모델을 동시에 보여 준다. 실시간 추론 지연이나 온라인 행동의 시작·종료 검출은 평가하지 않았다.

## 그림과 학습 실험 재현
```powershell
& $vision .\scripts\access_dance_03_compare.py .\datasets\wheelchair --action-figures .\actions --video .\inputs\wheelchair_input.mp4 --image-landmarks .\datasets\wheelchair\image_landmarks.npz --chair-video .\inputs\chair_frame000.png --chair-marks .\datasets\chair\image_landmarks.npz
& $torch .\scripts\access_dance_02_postprocess.py .\datasets\chair --train-actions --test-dir .\datasets\wheelchair --labels .\reviewed_segments.csv --review .\actions\wheel_review.csv --output .\retrain
```
inputs/wheelchair_input.mp4는 원본 분석용 영상을 642프레임·25 fps로 시간 정렬한 뒤 재압축한 무음 입력이다. inputs/chair_frame000.png는 그림에 사용된 의자 영상 첫 프레임이다. 이미 저장한 2D·3D 좌표를 사용하므로 영상 재압축은 모델 점수를 바꾸지 않는다. 둘 다 보고서의 추적·실험 재현용 자료다. 원본 출처는 https://www.pexels.com/video/person-on-a-wheelchair-dancing-8527465/ 및 https://www.youtube.com/watch?v=4zww0h9cHu0 이다.

기준 D는 어깨 중심의 좌표, J는 같은 좌표에서 오른손목·왼손목의 깊이 후보를 보정한 버전이다. 두 입력을 각각 같은 분류기로 학습했다. 휠체어에서 자세 모델이 단일 클래스로 쏠린 뒤, 각 창의 첫 자세를 빼는 D motion을 탐색했다. 이 모델에는 같은 시험 영상을 다시 사용했으므로 독립 추가 영상에서 결과를 재검증해야 한다.

8시점 × 8관절 × XYZ 값을 펼쳐 32개 은닉 유닛·ReLU·클래스 수만큼의 출력을 갖는 MLP로 학습했다. 짧은 동작 경계를 지키기 위해 각 학습 구간을 8시점으로 선형 보간했다. 학습 단계에는 좌우 반전과 좌우 관절 교환을 동시에 적용했다. 각 클래스 역빈도로 가중한 교차 엔트로피, Adam(학습률 0.003, weight decay 0.001), 100에포크, CPU 시드 11·29·47을 사용했다. D motion은 구간 내 첫 XYZ를 모든 시점에서 차감하며 동일한 나머지 조건을 사용한다. 25 fps의 데모에서 18프레임 창을 5프레임씩 옮겨 125회 평가한다.

시드별 결과와 각 확률은 actions/classification.json과 actions/predictions*.json에 있다. 10구간 일치 수는 D pose와 J pose 모두 0·0·0, D motion은 4·3·5다. 같은 원본 내 구간 하나 제외 검증의 수치는 D/J pose 8·8·7/13, D motion 7·6·6/13이다. 독립성의 단위는 원본 영상이며 증강본이나 같은 영상의 구간은 별개 영상으로 세지 않았다. 42.32 cm 부호 반전 오차는 정답이 있는 합성 데이터 결과다. 실제 휠체어 영상에 절대 깊이 정답은 없다.

## 코드 변경
scripts의 세 파일은 교수님 파일과 독립된 확장 스크립트다. 01은 추출, 02는 A~J 좌표·MLP 학습·구간 추론, 03은 원본 프레임·후보 비용·라벨 영상과 터미널 출력에 사용한다. 패치 01~11은 기존 공간 연구의 변경 이력이다. 12는 구간 분류와 실행 시각화를 추가한 변경 전체다. 현재 버전은 모션 델타와 고정 비용의 후보 관계를 사용하며 학습된 HPM-Net은 후속 단계다.