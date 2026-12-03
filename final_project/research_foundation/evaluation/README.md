# ACCESS DANCE 공통 평가와 후보 선택 실험

이 폴더는 기존 V1–V5에 공통 평가와 코드 점검을 추가한다. 기존 학습이나 시각화 산출물에는 쓰지 않는다. Work에서 수행한 계산은 `verified_synthetic_metrics.json`에 있다. 다음 GPU 실행과 실제 파일 감사의 결과는 아직 생성되지 않았다.

## 지금까지 확인 가능한 근거

| 구분 | 연산 또는 결과 | 판단에 쓸 수 있는 근거 |
|---|---|---|
| 조건부로 개선 | V1 Hexagonal | 합성 점수 12.95px, Square 13.29px. 사용자가 제공한 실사 점수에서는 Square 24.50px, Hexagonal 24.96px였다. |
| 후보 생성과 선택이 분리됨 | V1 Particle 이동 | 사용자 제공 기록에서 최선 후보 13.67→10.12px, 실제 출력 26.19→26.13px. 이동의 효과가 최종 선택에 거의 전달되지 않았다. |
| 조건부로 개선 | V2 신체 부분 조립 | 입자에서 직접 판독한 11.76px와 조립 후 7.30px는 그 실험 안에서 비교할 수 있다. 다른 영상과 실사 정답에 재현되는지는 미확인이다. |
| 작은 평균 변화 | V1 Molecular | 정답 주변 확률 15.0→15.9%로 보고됐고 일부 표본은 악화됐다. 점수 증가와 좌표 정확도는 별도다. |
| 조건부로 개선 | V4 지지–반대 점수 | Matched D 시드 416에서 13.236→9.034 크롭 px. 학생 후보 갱신 후 10.261px가 되어 이전 체크포인트를 유지했다. |
| 저하 | V4 영상·관절 가중치 | 같은 후속 설정에서 Uniform 9.429px, Source Prior 9.573px, Joint Agreement 9.578px, Combined 10.411px. 원본 영상 내부의 의사 좌표 지표다. |
| 합성에서 측정 | V5 상대 회전 중심 | 알려진 2D 입자 그룹에서 잔차 가중 회전 중심이 추적 오류에 강했다. 실사에서는 이전 MediaPipe 그룹이 입력인 보조 경로다. |
| 다시 검증 필요 | HPM-Net V1–V4와 기존 HPM-Pose/Field 체크포인트 전체 | 현재 Work는 PowerShell을 시작하지 못해 실제 소스·아카이브를 전체 열어 비교할 수 없다. 통합 실행의 인벤토리는 파일 위치, 모델 연산, 가중치 위치와 실험 로그를 확인하는 첫 단계다. |

여기서 자세 추정 수치의 단위는 각각의 원래 실험 정의를 따른다. 위 표의 숫자를 다른 평가셋과 해상도에 걸쳐 순위화하면 모델이 좋아졌는지 판단할 수 없다. V4 Matched는 신규 영상으로 기존 프레임 일부를 대체했고 Full은 동일 스텝에서 고유 프레임 수를 늘렸다. 영상 다양성과 원본에 대한 학습량이 함께 바뀌었다. V5 후보 수는 같은 분류기의 정확도로 환산할 수 없다.

## 구조를 바꾸기 전에 확인할 연산

- Conv2d에서는 출력 채널별 커널과 입력 패치의 곱을 더하고 bias를 한 번 더한다. stride와 padding은 입력 위치에 대응하는 출력을 바꾸고, dilation은 커널이 참조하는 픽셀 사이 간격을 바꾼다. PyTorch `Conv2d._conv_forward`는 이 매개변수를 `F.conv2d`로 전달한다. Torchvision의 deformable convolution은 각 커널 위치의 offset을 별도 텐서로 받는다. 이미지 위치에 따라 관측 위치를 학습하는 기존 방법이다. [PyTorch 구현](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/conv.py) · [Torchvision 구현](https://github.com/pytorch/vision/blob/main/torchvision/ops/deform_conv.py)
- Pooling은 국소 영역을 대표값으로 줄인다. 평균과 최대를 쓰면 공간 위치를 잃는 방식이 다르다. GroupNorm은 특징을 채널 그룹별로 정규화하고 SiLU는 `x * sigmoid(x)`를 적용한다. Attention과 message passing은 어떤 이웃의 특징을 얼마만큼 합칠지 다룬다. 후보 순위 실험에서는 이 연산들을 동시에 바꾸지 않는다.
- DSNT 공개 구현은 공간 점수를 기대 좌표로 변환한다. MMPose의 SimCC 디코더는 x와 y 축의 최대점을 뽑고 설정에 따라 DARK로 국소 보정한 다음 분할 비율을 되돌린다. 두 위치 사이의 평균을 출력하는 것과 후보 하나를 선택하는 것은 서로 다른 판독이다. 양의 온도 스케일은 argmax 순서를 보존한다. 온도만 바꿔 argmax 정확도가 달라졌다면 구현과 동률을 확인해야 한다. [DSNT 소스](https://github.com/anibali/dsntnn/blob/master/dsntnn/__init__.py) · [SimCC 디코더](https://mmpose.readthedocs.io/en/latest/_modules/mmpose/codecs/simcc_label.html)

첫 실사는 기존 Matched A Round 0 체크포인트에서 지지–반대 강도 0으로 고정한다. 같은 RGB 크롭과 기존 32×32 격자 및 위치 보정에서 16개를 저장한다. 후보 수정 없이 최고점, 확률기댓값, 이웃 후보 지지도, 동일 특징의 hard/soft 순위 손실을 비교한다. 기존 좌표 교사는 이 실험의 학습 및 평가 참조로만 쓰인다. 주어진 크롭에서 RGB로 추론하는 조건이며 새 영상에서 사람이 어디 있는지 찾는 검출 성능은 포함하지 않는다.

이웃 지지도는 후보 간 거리로 만든 가우시안과 점수 질량을 결합한다. 학습 순위는 상대 로짓과 지지도에 작은 보정 가중치를 학습한다. Soft 순위 손실은 `exp(-distance / 2)` 비율로 목표 확률을 나눠 가까운 여러 후보에 신호를 준다. 이 값과 가중치는 사전 지정 초기 조건이다. 합성 수치 검사에서는 가장 높은 원점수를 의도적으로 오답 쪽에 놓았다. 그 기준선 26.10px에서 후보 뭉침이 정답 근처에 주로 생기는 경우 13.41px, 오답 쪽으로 이동한 경우 22.83px였다. 세 시드의 개발 자료에서 가중치를 고른 뒤 생성이 분리된 평가 표본에 적용했다. 이 검사로 실사 순위 개선을 주장할 수 없다. [실험 스크립트](verify_fixed_candidates.mjs) · [결과](verified_synthetic_metrics.json)

## 공통 평가에서 입력할 자료

`score.py`에는 모델별 입력을 맞추는 작은 CSV 계약이 있다. 이름이나 좌표계가 다른 기존 모델은 평가지표를 다시 계산하기 전에 이 형식으로 내보낸다.

- 자세는 `recording,person,frame,joint,x_px,y_px` 형태의 **원본 영상 좌표**를 사용한다. 기준 CSV는 `split,split_group,reference_source,visibility,scale_px`를 더 사용한다. `scale_px`는 같은 평가에서 동일한 정의를 사용한 실제 주석 기준 인체 스케일이다. 예를 들어 가시적인 양쪽 어깨 사이 거리를 모든 모델에 공통으로 적용할 수 있다. 좌표가 있는 가림 관절은 별도로 집계한다. NME는 반환된 점에서 평균을 내고 PCK의 분모에는 참조가 있는 전체 점을 포함시켜 미검출을 실패 처리한다. 관절·가림·영상·출연자별 지표와 coverage를 기록한다.
- 행동은 `recording,person,segment_id,start_s,end_s,label`을 사용한다. 기준 CSV는 `split,split_group,reference_source`를 더 사용한다. 실제 시작 및 끝이 다른 예측을 같은 사례로 승인하지 않는다. 원본 30개 이름을 `--labels` JSON 배열로 공급한다. Accuracy, Macro F1, 클래스별 Recall과 혼동 행렬을 계산한다. 지원 데이터가 없는 클래스는 지표를 비워 둔다. 영상과 출연자별 점수도 저장할 수 있다.
- 두 CSV의 `--source human|public|synthetic|pseudo`는 평가할 기준 하나를 지정한다. `split_group`은 영상·출연자 누출을 피하기 위한 사전 그룹이다. 그룹 간 중복이 있으면 평가를 중단한다. 최종 독립 테스트 점수는 학습 실험에 전달하지 않는다.
- 공개 인간 관절 데이터와 현재 파일럿 주석의 프레임 키·원본 좌표 정합은 별도 확인이 필요하다. 이 실행에는 실제 주석 자료를 자동으로 추정해 채우는 절차가 없다.

## 실행

```powershell
& 'C:\Users\smsmv\ACCESS-DANCE\final_project\research_foundation\evaluation\run_research.ps1'
```

이 명령은 평가 회귀 검사와 로컬 파일 인벤토리, 고정 후보 GPU 실험, 15Hz 행동의 관절 좌표·RGB 특징·관절 관계 세 경로 비교, 기존 V5 실사 실험 및 MP4를 실행한다. `-SkipV5`로 새 공통 실험까지만 실행하거나 `-ScoreOnly`로 평가 회귀 검사만 실행할 수 있다. 출력은 새 `evaluation/runs/review_*`다.

새 행동 경로 실험에서 두 Ballet 클립은 항상 한 그룹이다. Chelsie 또는 Ballet 전체를 유보한다. 모델 구조, 시간 창, 기존 15Hz 의사 참조와 평가 프레임을 고정하고 세 단일 경로와 결합을 비교한다. 이 실행의 Macro F1은 실제 행동 정답을 다룬 공통 평가와 분리한다. 검토 자료가 확보되면 위 CSV 계약으로 학습에 사용되지 않은 라벨 구간의 실제 지표를 계산한다.
