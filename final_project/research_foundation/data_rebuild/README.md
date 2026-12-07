# ACCESS DANCE 공개 정답 데이터

2026-12-07 기준 실행 상태는 코드 작성까지다. Work의 관리형 Windows 샌드박스가 PowerShell을 시작하지 못했다. 브라우저에서 UIW 샘플의 공개 페이지를 확인했지만 다운로드 연결이 끊겼다. 이 작업에서 로컬에 도착한 것으로 검증된 새 원본 RGB, 주석, 영상은 0개다. 현재 드라이브 여유 공간, 로컬 전체 파일 목록, 회귀 테스트, GPU 재학습도 검증 전이다.

## 우선 확보 순서

| 데이터 | 확인한 범위 | 이 단계의 처리 |
|---|---|---|
| UIW | WheelPose README의 별도 공개 샘플은 sampled_UIW.zip이다. 프로젝트 홈페이지의 users-in-wheelchairs.7z는 Drive에서 2.0G로 표시됐다. README 본문은 전체를 2,464 RGB 이미지, 84개 원본 영상, 16개 행동 범주로 소개하고 테스트 항목에서는 2,461개라고 적는다. | 작은 ZIP을 먼저 가져와 실제 주석과 RGB를 대조한다. 전체 자료는 연구진 요청 절차를 사용한다. 원본 영상과 출연자 관계가 확인되기 전에는 UIW 샘플 전체를 평가 묶음 하나로만 사용한다. |
| COCO Keypoints 2017 | 공식 train/val 주석 ZIP 약 241MB. 전체 이미지 ZIP은 train 약 18GB, val 약 1GB다. 17점, COCO person 인스턴스, 개별 이미지 라이선스 ID가 제공된다. | 기본은 공식 주석과 최대 train 192장, val 64장이다. 파일명에 기반해 공식 RGB를 받는다. 전체 원본 ZIP 단계는 명시적으로 선택할 수 있다. |
| BABEL | 다운로드가 로그인으로 연결된다. 공식 train/val/test, 초 단위 구간, 복수 범주가 있다. 라벨은 사람 작성이고 원천 운동은 AMASS 모션캡처다. | 계정에서 확보한 공식 JSON을 변환한다. 의미를 검수한 대응표만 ACCESS DANCE 라벨에 반영한다. AMASS 모션 파일은 BABEL JSON과 별도로 확보해야 한다. |
| 자체 추가 녹화 | 파일만으로 인물과 같은 원본 영상 여부를 확정하기 어렵다. | 영상과 PTS를 검사하고 sha256 중복을 찾는다. 등록된 학습 영상에서만 선택적으로 MediaPipe 33점, 상체 ROI와 구간 후보를 만든다. |
| PoseTrack | 영상 프레임, 관절 및 트랙 평가에 적합하다. 공개 논문과 MMPose 변환 문서는 확인했다. | 원본 배포·권리와 선택한 버전의 트랙 스키마를 확인한 뒤 적용한다. DensePose-PoseTrack 주석 라이선스는 원본 영상에 그대로 적용하지 않는다. |
| MPII Human Pose | 공식 주석 12.5MB, 이미지 12.9GB. 주석/코드는 Simplified BSD. 공식 페이지는 이미지 권리로 인해 상업적 이용이 불가하다고 명시한다. | 공식 관절 정의와 MAT 형식 어댑터가 남아 있다. |
| AIST++ | 공식 주석과 영상 수집 단계가 별도다. 영상은 원본 AIST Dance Video Database 약관을 확인해야 한다. | 기립 댄스의 상체 후보로 사용한다. 추정·재구성 관절은 mocap 또는 직접 주석과 같은 필드 값으로 합치지 않는다. |
| Human3.6M / H3WB | Human3.6M 원본 접근에는 등록이 필요하다. H3WB 주석 저장소는 MIT 라이선스이며 그 주석은 Human3.6M 멀티뷰 기반으로 구축됐다. | H3WB의 MIT 범위를 Human3.6M RGB에 확대 적용하지 않는다. 원본 데이터 승인 후 좌표계 및 카메라 검사부터 진행한다. |
| NTU RGB+D | ROSE Lab이 다운로드 신청을 검토하고 승인한 계정에 접근을 부여한다. | 박수 등의 통제된 장면부터 검토한다. Kinect 스켈레톤의 생성 방식을 모션캡처 정답과 구분한다. |

- UIW 공개 샘플과 전체 요청 안내는 [WheelPose README](https://github.com/hilab-open-source/wheelpose#testing-set), [샘플 ZIP](https://drive.google.com/file/d/1-TpDAAtVUAZ3hY0W1URaTRfMtA3fhnaU/view)에 있다.
- COCO 주석은 CC BY 4.0이다. COCO가 원본 이미지 권리를 소유하지 않으므로 이미지별 라이선스 URL/ID와 Flickr 출처 URL을 함께 남긴다. [COCO 약관](https://cocodataset.org/dataset/termsofuse.htm) · [공식 배포 목록](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)
- BABEL은 개인 단위 비상업 용도 라이선스로 제3자 제공 제한이 있다. 원본 라벨·모션 및 변환 결과를 공개 저장소에 올리지 않는다. [데이터](https://babel.is.tue.mpg.de/data.html) · [약관](https://babel.is.tue.mpg.de/license.html)
- [MPII](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download) · [PoseTrack](https://posetrack.net/) · [MMPose 데이터 문서](https://github.com/open-mmlab/mmpose/blob/main/docs/en/dataset_zoo/2d_body_keypoint.md)
- [AIST++](https://google.github.io/aistplusplus_dataset/download.html) · [Human3.6M 변환 안내](https://github.com/facebookresearch/VideoPose3D/blob/main/DATASETS.md) · [H3WB 주석 및 라이선스](https://github.com/wholebody3d/wholebody3d) · [NTU RGB+D 신청](https://rose1.ntu.edu.sg/dataset/actionRecognition/)

### UIW 전체 데이터 요청 시 기재할 내용

공식 README는 전체를 요청할 수 있다고 안내하며 별도의 신청 양식은 확인되지 않았다. 논문 연락처 William Huang에게 소속, 수업 또는 연구명, 비상업적 착석 댄스 자세 추정 연구, 필요한 RGB·주석·가시성·원본 영상 그룹·공식 분할, 내부 저장 및 공개 재배포 범위를 설명한다. 라이선스가 코드의 MIT와 별도인지도 확인한다. 초안은 [UIW_REQUEST.md](UIW_REQUEST.md)에 있다.

## 좌표와 출처

관절 CSV는 원본 이미지 픽셀을 보존한다. COCO의 `v=0`은 빈 좌표, `v=1`은 가려진 주석, `v=2`는 가시 주석으로 매핑한다. 어깨, 팔꿈치, 손목과 양쪽 hip을 학습에 사용하고 17점은 CSV에 그대로 남긴다. 양쪽 hip은 하나의 골반 중심점과 구분한다. COCO에는 깊이와 영상 시간이 없으므로 해당 필드를 채우지 않는다. `dataset_origin=public`과 `annotation_method=human`은 독립 필드다. 기존 `evaluation/score.py`에는 `--source human`으로 입력한다. 카메라 3D 또는 모션캡처 좌표는 이 2D 변환기를 통과시키지 않는다.

BABEL은 공식 dense split의 원본 시간과 라벨, 범주를 보존한다. 복수 행동은 겹치는 구간으로 남긴다. 조건부 단일 시퀀스 주석만 전체 길이로 펼친다. 공식 분할에 동일 모션 파일 키가 중복되면 중단한다. 대상 모델의 30개 이름은 별도 JSON 배열을 읽고 그대로 유지한다. `proc_label,access_label,status` CSV의 `reviewed_exact` 행만 적용한다. 계보가 없는 사람 수는 결측으로 남긴다. BABEL 행동 주석의 `anntr_id`는 출연자 ID로 사용하지 않는다. `action_coverage.json`에는 제공한 원본 액션 CSV의 출처별 사용 가능한 구간, 영상 및 확인된 출연자 수가 기록된다.

## 재학습과 비교

기존 Square를 사용한다. A는 기존 동결 체크포인트, B는 공개 인간 주석, C는 원본 착석 의사 라벨, D는 이들을 균등 혼합한 데이터, E는 D와 동일한 샘플에서 지지–반대 점수만 켠 실험이다. B–E는 같은 샘플 상한, 스텝, 학습률, 시드를 쓴다. F 옵션은 기존 RTMPose와 MediaPipe 호출 경로로 같은 사람 바운딩 박스를 평가한다. 도구마다 입력 크롭 함수와 내부 해상도가 다르며 결과 좌표는 동일한 원본 픽셀에 복원한다. 손으로 표시한 박스가 주어진 관절 실험이다. 별도 검출 성능은 포함하지 않는다.

COCO 공식 val에서 뽑은 이미지와 UIW 샘플은 학습에 전달하지 않는다. COCO는 일반 자세 벤치마크이며 기존 모델의 사전학습 이력은 별도 감사 대상이다. UIW를 독립 휠체어 도메인 비교에 사용하더라도 이 공개 샘플의 출연자 독립성을 확정하려면 영상·인물 그룹이 필요하다. 같은 원본 좌표에서 PCK, 정규화 오차, 시야 및 관절별 지표를 기록한다. top-16 안에 가까운 후보가 있는 빈도와 선택률도 기록한다.

모델 참조는 기존 모델을 대신 쓰기 위한 것이 아니다. RTMPose SimCC는 2D 격자에 있는 후보를 각각의 x·y 분포로 표현하며 공개 디코더는 최대점과 선택적 DARK 보정을 사용한다. DSNT는 확률 질량의 기댓값을 좌표로 읽는다. Detectron2는 ROI 내 키포인트 손실, HRNet은 해상도별 분기, VideoPose3D는 2D 시계열에서 3D를 복원하는 경로 비교에 해당한다. 이 실행은 후보 판독을 통제하고 학습 타깃만 검증하는 단계다. [RTMPose/MMPose](https://github.com/open-mmlab/mmpose) · [HRNet](https://github.com/HRNet/HRNet-Human-Pose-Estimation) · [MediaPipe](https://github.com/google-ai-edge/mediapipe) · [VideoPose3D](https://github.com/facebookresearch/VideoPose3D) · [DSNT](https://github.com/anibali/dsntnn) · [Detectron2](https://github.com/facebookresearch/detectron2)

## 로컬 실행

```powershell
Set-Location -LiteralPath 'C:\Users\smsmv\ACCESS-DANCE\final_project\research_foundation\data_rebuild'
.\run_data_rebuild.ps1
.\run_data_rebuild.ps1 -Coco -TrainSquare
```

첫줄 이후 첫 명령은 테스트와 프로젝트 인벤토리만 만들며 외부 데이터를 받지 않는다. COCO 약관을 검토한 뒤 두 번째 명령으로 기본 샘플과 GPU 실험을 실행할 수 있다. `-FullCocoImages`는 두 공식 RGB ZIP을 받으므로 저장 공간을 먼저 확인한다. ZIP과 변환 데이터는 동시에 남는다. 기존 체크포인트가 기본 위치와 다르면 `-Baseline`으로 지정한다. `-Teachers`는 기존 ONNX/MediaPipe 경로를 함께 평가한다.

- UIW ZIP을 확보한 뒤 `-UiwZip '…\sampled_UIW.zip'`을 추가한다. JSON 후보가 여러 개면 오류 메시지에 나온 올바른 archive member를 `-UiwEntry`로 지정한다. 팀이 공유한 데이터 구조가 COCO 형식이라면 직접 추출한 JSON에 `pose_data.py --uiw-json … --uiw-images …`도 사용할 수 있다.
- BABEL은 공식 JSON 폴더 경로를 `-Babel`로 공급한다. `-Catalog`는 현재 30개 이름을 담은 JSON 배열, `-Mapping`은 검수한 대응 CSV다. `-ProjectActions`에는 CSV의 `recording,person,start_s,end_s,label,split,reference_source`를 공급한다.
- 추가 녹화는 `-Videos`에 폴더를 지정한다. 의사 라벨도 만들려면 `-RecordingRegistry`와 `-ExtractPseudo`를 지정한다. 등록 CSV는 `path,recording,person,split_group,split` 열을 사용한다. 같은 원본이나 인물의 클립들은 다른 분할에 지정할 수 없다.
- 기존 15Hz HPM-Net의 독립 행동 경로 실험은 [공통 평가 실행기](../evaluation/README.md)를 사용한다. 검수된 행동 구간이 아직 이 재구축에 연결되지 않아 30개 실제 학습 사례와 정확도는 계산 전이다.

원본과 모든 실행 산출물은 이 폴더 아래 Git 제외 경로인 `work/`에 저장한다. 다운로드한 ZIP은 캐시를 공유하고 새 변환과 훈련은 매번 새 디렉터리를 사용한다.
