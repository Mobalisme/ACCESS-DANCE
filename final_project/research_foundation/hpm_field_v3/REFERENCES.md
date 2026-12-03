# 외부 코드에서 확인한 연산과 V3의 선택

| 자료 | 확인한 연산 | 이번 실험과의 관계 |
|---|---|---|
| [DSNT 구현](https://github.com/anibali/dsntnn/blob/master/dsntnn/__init__.py) | dsnt는 공간 분포에서 좌표의 기댓값을 구한다. sharpen_heatmaps는 분포를 거듭제곱한 뒤 다시 정규화한다. | 가중치를 고정하고 분포의 온도와 최종 좌표 읽기를 독립적으로 변경했다. |
| [Bias-Compensated Integral Regression 논문, 식 18](https://arxiv.org/abs/2301.10431) | 균일 배경의 기여를 제거하는 보정은 softmax 정규화 상수 C와 영상 크기에 의존한다. 논문은 가우시안 prior로 학습하는 방법도 제시한다. | V1 logit의 절대 영점은 정의되지 않는다. V3는 관측된 최소 확률을 균일 배경으로 놓고 그 질량을 제거했다. shift에 불변인 자체 추론 변형이며 논문 전체의 재현 실험은 남아 있다. |
| [MMPose DARK의 Taylor 구현](https://mmpose.readthedocs.io/zh-cn/0.x/_modules/mmpose/core/evaluation/top_down_eval.html) | 정수 최대점의 gradient와 Hessian으로 국소 최대 좌표의 잔차를 계산한다. | Square에서 3×3 이항 평활, 음의 정부호 검사, 1셀 보정 상한을 둔 변형을 실행했다. 비정규 격자에 정사각형 이산 Hessian을 적용하지 않았다. |
| [SimCCLabel 구현](https://mmpose.readthedocs.io/en/latest/_modules/mmpose/codecs/simcc_label.html) | 입력 좌표를 split ratio에 따라 두 축의 독립적인 범주로 매핑한다. 분류 표적과 디코딩에 같은 배율을 쓴다. | 2차원 후보의 결합분포를 유지한 이번 실험과 비교할 별도 재학습 기준이다. x와 y 주변 분포만으로 팔 교차시 양봉의 대응이 사라지는지도 검사할 수 있다. |
| [KPConv 학습 설정](https://github.com/HuguesTHOMAS/KPConv-PyTorch/blob/master/train_S3DIS.py), [KPConv 구현 설명·소스](https://pytorch-pointcloud.org/0.0.14/api/layers/) | 커널별 가중 행렬과 커널까지 거리의 영향 함수를 구분한다. 학습 설정에서 선형 영향, 이웃 합산 및 repulsion 범위를 따로 조절한다. | V3는 이웃 수·이동 거리·소속 점수·확률 전달을 각각 제거할 수 있게 했다. KPConv의 3D 커널을 이식한 실험은 아니다. |
| [EGNN E_GCL](https://github.com/vgsatorras/egnn/blob/main/models/egnn_clean/egnn_clean.py) | coord2radial이 거리 제곱과 방향을 반환한다. edge_model의 출력을 coord_model에서 좌표 차에 곱해 집계하고 node 특징을 별도로 갱신한다. | 후보 위치와 점수만의 효과를 별도 실험으로 측정했다. 영상에 대한 회전 등변성을 가정하지 않았다. |
| [Slot Attention 모델](https://github.com/google-research/google-research/blob/master/slot_attention/model.py) | 입력마다 슬롯 간 softmax, 다시 입력 축으로 정규화한 가중평균, GRU 갱신과 MLP 잔차를 사용한다. | 공간 샘플의 개수와 실제 면적의 차이에 주목했다. V3는 명명된 신체 소속을 유지하고 분열·병합된 셀의 기여를 면적으로 보정한다. |
| [3D Gaussian Splatting의 densify_and_split](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py) | gradient 임계값과 스케일 조건으로 분리 대상을 정하고 부모 좌표·스케일로 자식들을 생성한다. | V3는 단일 2D 프레임에서 낮은 영역의 병합과 높은 영역의 분열을 짝지었다. 매 프레임 후보 256개를 유지한 상태에서 점 질량과 면적 밀도를 비교한다. |
| [TAPIR 모델](https://github.com/google-deepmind/tapnet/blob/main/tapnet/models/tapir_model.py) | 프레임별 위치 분포로 초기화한 뒤 refine_pips에서 위치·가림 추정을 반복 보정한다. | V3에서는 관측 가능성과 조건부 위치를 별도로 학습했다. 시간 추적은 기존 V2 실험 결과를 유지한다. |
| [Part Affinity Fields 논문](https://openaccess.thecvf.com/content_cvpr_2017/html/Cao_Realtime_Multi-Person_2D_CVPR_2017_paper.html) | 두 관절 후보 사이의 선분을 따라 방향 정합을 평가한다. | 다음 순위 모델의 비교 가설은 팔의 투영 길이 대신 상완·전완 경계에 걸친 실제 시각적 지지를 쓰는 것이다. |

V3에서 설계하고 검증한 부분은 고정 셀 면적 보정, 동일 예산의 1·4·7 입자 배치, 관절에 부착 가능한 부분과 RGB를 함께 입력받는 잔차 경쟁, 그리고 후보 생성과 순위 오차를 분리한 비교 절차다. 세계 최초라는 주장은 검증하지 않았다.
