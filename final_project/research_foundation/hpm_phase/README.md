# HPM-Phase 결과 (P 시리즈)
- `phase_eval_20261211.json` / `.log`: `python -m motion_core.phase_eval data\capture_keypoints --out ...` (2026-12-11, 클라우드 CPU에서 실행)
- 데이터: UTD-MHAD MediaPipe 키포인트(한 사람 동작, 춤 아님). 실험 설계와 해석은 `data_rebuild/audit_20261209/EXPERIMENTS_20261209.md`의 2026-12-11 절.
- 코드: `motion_core/phase.py` (DTW, 실시간 정렬, 개인 비교 `compare_solo`), `motion_core/phase_eval.py`.
