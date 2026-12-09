# ACCESS DANCE 데이터 선정 원칙 (2026-12-09 결정)

ACCESS DANCE는 장애를 분석하는 AI가 아니라 **춤을 분석하는 AI**다. 목표는 하반신 움직임에 제약이 있는 사람도 춤을 배우고 즐길 수 있게 하는 것이다. 재활이나 신체 기능 평가를 위한 프로젝트가 아니다. 그래서 데이터의 수집 목적과 이 프로젝트의 사용 목적이 맞는 자료만 학습에 쓴다.

## 사용하는 데이터 종류
1. 일반 인체 관절 정답: COCO, COCO-WholeBody, WheelPose/UIW
   - UIW는 휠체어 사용자의 자세 추정을 개선하기 위해 만든 자료다. 재활 수행 평가 자료가 아니므로 사용한다.
2. 일반 상체 행동·제스처 영상: UTD-MHAD, NTU RGB+D(승인 시), IPN Hand
3. 실제 댄스·안무 영상: AIST++ 등
4. 실제 착석 댄스·휠체어 댄스 영상: 공개 영상, 직접 촬영

## 학습에서 제외하는 데이터 (파일은 삭제하지 않음)
| 자료 | 이유 | 처리 |
|---|---|---|
| Upper Limb Stroke Rehabilitation | 편마비 환자 자가 재활 운동 | 받지 않음 |
| UCO Physical Rehabilitation | 재활 운동 | 신청하지 않음 |
| EHWGesture | 임상 제스처 | 받지 않음 |
| UL-RED (`research_foundation/hpm_v3/external/ULRED_*`) | 재활 운동 | 기존 파일은 보존. 앞으로의 학습에서 제외 |
| SAFER-Activities | 낙상·신체 활동 모니터링 중심 | 보류 |

`capture_pipeline.py`는 sessions.csv의 source가 `EXCLUDED_SOURCES`에 들어 있으면 감사와 학습에서 자동으로 뺀다.

## 예외: REHAB24-6 (이미 다운로드 중이던 자료, 2026-12-09 사용자 결정으로 활용)
- 쓰는 범위:
  - HPM-Pose의 실제 관절 정답(모션캡처 2D·3D) 학습과 평가
  - 일반 팔 움직임(팔 옆으로 들기, V·W 팔 동작)의 기초 학습
- 수행 정확도 라벨(정상/비정상)은 쓰지 않는다. 정상 수행 반복 구간만 쓴다. 신체 기능 평가에는 쓰지 않는다.
- 다리 운동, 스쿼트, 팔굽혀펴기 구간은 쓰지 않는다.
- 라이선스는 CC BY-NC 4.0이다. 보고서에 인용하고 재배포하지 않는다.

## 학습과 평가 구성
- 기초 학습: 일반 행동 영상과 기립 댄스 영상 (`posture=standing`)
- 특화 학습: 착석 댄스 영상 (`posture=seated`)
- 평가는 기립과 착석을 **따로** 보고한다. 기립 영상만으로 클래스별 영상 수를 채운 경우, 착석 행동 분류가 완성됐다고 보지 않는다.
- 최종 테스트는 직접 촬영한 착석 영상으로 한다. 학습과 검증에는 쓰지 않는다.
- 교수님 조건(클래스당 서로 다른 영상 5편)은 `capture_audit.csv`에서 착석과 기립을 나눠 계속 추적한다.

## 이용 조건 기록 (2026-12-09 확인)
| 자료 | 조건 | 받는 방법 |
|---|---|---|
| COCO Keypoints | 주석 CC BY 4.0, 이미지는 Flickr 원저작자 | 자동(`run_data_rebuild.ps1`) |
| COCO-WholeBody | 주석 CC BY-NC 4.0(SenseTime), 연구·비상업 전용. 이미지는 COCO | Google Drive / OneDrive 수동 |
| WheelPose/UIW 샘플 | 공개 샘플, 재배포하지 않음 | 확보 완료 |
| UTD-MHAD | 라이선스 명시 없음, 논문 인용 요청 | 브라우저(RGB_Data.zip) |
| AIST++ | 주석 라이선스 명시 없음. 영상은 AIST Dance Video DB 이용약관에 동의해야 함 | 주석 zip, 영상은 downloader.py |
| IPN Hand | 데이터·주석 CC BY 4.0, 인용 요청 | Google Drive(MP4 4.6GB, 주석 364KB) |
| RGB Natural Hand Gestures | CC BY 4.0. 다만 Mendeley 사이트 하단에 AI 학습 권리 유보 문구가 있음. 출연자 2명 | 보류(출연자가 적음) |
| NTU RGB+D | ROSE Lab 신청·승인 | 신청 필요 |
| 착석 댄스 공개 영상(YouTube 등) | 영상별 저작권. 학습 허용 여부가 명시되지 않은 경우가 많음 | 수업 연구용으로 출처를 표기한다. 원본 영상은 재배포하지 않고 키포인트만 저장한다 |
