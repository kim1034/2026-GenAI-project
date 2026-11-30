# 팀 공유용 실험 자료

기준일: 2026-11-16. **승인된 V1.4 축소 범위 완료 / A·B 본시험 미실행.**

- **2026-11-30 추가 — 온도 기준선(A′) 결과**: [브라우저 보고서](https://kim1034.github.io/2026-GenAI-project/results/followup_temp/) · [HTML 원본](followup_temp/index.html) · [분석 수치](followup_temp/data/analysis.json) · [조건별 CSV](followup_temp/data/metrics.csv) · [비교 CSV](followup_temp/data/comparisons.csv) · [문항별 점수](followup_temp/data/per_problem_scores.csv) · [온도 선택 기록](followup_temp/data/selection.json) · [LOCK](followup_temp/data/LOCK.json). 주 비교 C′−A′ = +0.0047, 95% CI [−0.0061, +0.0157] (±0.02 안에서 동등).
- **2026-11-26 추가 — A·B 보완 결과**: [브라우저 보고서](https://kim1034.github.io/2026-GenAI-project/results/followup_ab/) · [HTML 원본](followup_ab/index.html) · [분석 수치](followup_ab/data/analysis.json) · [조건별 CSV](followup_ab/data/metrics.csv) · [비교 CSV](followup_ab/data/comparisons.csv) · [α 선택 기록](followup_ab/data/selection.json) · [보완 LOCK](followup_ab/data/LOCK.json). 주 비교 D−B = +0.0125, 95% CI [−0.0033, +0.0285] (우열 미확정). 아래 항목은 2026-11-16 기준 V1.4 자료다.
- [브라우저 보고서](https://kim1034.github.io/2026-GenAI-project/results/) · [HTML 원본](index.html)
- [결과 상세](report.md) · [수행 과정](process.md) · [A·B 보완 계획 초안](plan.md) · [후속 기록 양식](record-template.md)
- [지표 CSV](data/metrics.csv) · [비교 CSV](data/comparisons.csv) · [K 곡선 CSV](data/k_curve.csv) · [공유용 요약 JSON](data/summary.json)
- [확정 LOCK](evidence/LOCK.md) · [출처·해시 목록](evidence/provenance.json)

HTML은 저장소를 ZIP으로 내려받아 `docs/results/index.html`을 열어도 읽을 수 있다. 그림·자료 링크를 사용하려면 하위 폴더를 함께 보관한다. 인쇄 메뉴에서 PDF 저장도 가능하다.

공개 자료는 원본 집계·그림과 공유용 파생 문서다. 전체 원시 응답·뱅크·로그·코드 bundle 약 3.37GB는 로컬 검증 백업으로 보존하며 이 저장소에는 올리지 않았다. 외부 모델 가중치 캐시는 백업에서 제외됐다. 현재 main 코드와 실제 실행한 봉인 코드의 일치를 주장하지 않는다. 실제 실행 LOCK 커밋은 `1d66a23e344f273eeb8a5f5cd0d7a18b9135d14e`이며 로컬 bundle에 보존되어 있다.
