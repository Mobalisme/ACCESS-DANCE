# 인머러 2 연구 자료

원본 위치는 `C:\Users\smsmv\OneDrive\文档\ChatGPT\인머러 2`다. 연구 자료 846개(924,478,420바이트)를 기존 트리와 분리해 복사하고 각 파일의 SHA-256을 원본과 대조했다. `import_manifest.csv`에 상대 경로, 바이트 수, 해시를 기록했다. 원본에 있던 환경, Python 캐시, 배포·업로드 전용 묶음은 이 목록의 범위에서 제외했다. 개별 연구 디렉터리 안에 이미 들어 있던 배포본은 함께 보존했다.

| 이전 연구 | 현재 위치 |
|---|---|
| 자체 자세 모델, 훈련·평가·추론 코드 | `HPM-Pose-Study/` |
| RGB 크롭, 원본 프레임, 학습·수동 판독 매니페스트 | `HPM-Pose-Study/data/` |
| 3시드 모델과 이전 평가 | `HPM-Pose-Study/runs*`, `HPM-Pose-Study/evaluated*` |
| 재실행된 RTMPose·MediaPipe 좌표 | `HPM-Pose-Study/track_a_replay/` |
| 합성 RGB·깊이·가림, 관절 Z 좌표, 진단 | `HPM-Pose-Study/synthetic/`, `HPM-Pose-Study/diagnostics/` |
| 행동 분류 연결, 구성별 실험 | `HPM-Pose-Study/action/`, `ACCESS_DANCE/hpm_net/` |
| RGB·깊이·동작 분석 및 과거 패치, 라벨 구간, 결과물 | `ACCESS_DANCE/results/`, `ACCESS_DANCE/course_extensions/`, `access_dance_motion/` |

기존 프로젝트의 `research_foundation/v1`, `hpm_v2`~`hpm_v4`, `scripts`, `access_dance_final/rgb_hpm`, `access_dance_final/annotations/label_definitions.csv`는 원래 경로에서 사용한다. 새 연구의 진입점은 [HPM Field](../hpm_field/README.md)다. 이전 실험의 보고서와 재현 스크립트는 작성 당시 원문이므로 일부 경로가 당시 작업 환경을 가리킨다.

두 개의 100MB 초과 원본 프레임 캐시, 체크포인트, 동영상 등은 로컬에서 열 수 있다. Git은 이 폴더의 캐시 제외 규칙과 저장소 기존의 체크포인트·동영상 제외 규칙을 적용한다.
