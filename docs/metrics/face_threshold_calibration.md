# Face-match threshold calibration

Generated 2026-12-01T10:57:57+00:00 by `backend/scripts/calibrate_face_threshold.py`.
Report only: the threshold was not changed.

**Verdict: too small to trust.**
- only 0 genuine samples (want 100+ from many people)
- only 3 enrolled users, i.e. 3 independent faces behind the impostor pairs (want 20+)

## Samples

- Genuine used: 0 (0 censored at >= 0.60), by source: none
- Genuine left out (legacy template): 0
- Impostor used: 3 (0 live impostor trials, 3 template pairs from 3 users with a current template)
- Impostor pairs left out (a legacy or unknown template): 12
- Templates in the database: {'unknown': 3, 'current': 3}
- Note: verification_results.csv: no face_match_value column (older layout); skipped
- Note: server.log: 0 identity distance lines

## FAR / FRR

Match rule: distance < threshold. FRR range = censored samples accepted / rejected. FAR 95% upper is a one-sided bound (rule of three at zero errors).

| threshold | FRR | FRR max | false rejects | FAR | FAR 95% upper | false accepts |
|---|---|---|---|---|---|---|
| 0.40 | n/a | n/a | 0 | 0.0% | 100.0% | 0 |
| 0.45 | n/a | n/a | 0 | 0.0% | 100.0% | 0 |
| 0.50 | n/a | n/a | 0 | 0.0% | 100.0% | 0 |
| 0.55 | n/a | n/a | 0 | 33.3% | 74.6% | 1 |
| 0.60 | n/a | n/a | 0 | 100.0% | 100.0% | 3 |
| 0.65 | n/a | n/a | 0 | 100.0% | 100.0% | 3 |
| 0.70 | n/a | n/a | 0 | 100.0% | 100.0% | 3 |

## Equal error rate

Not computable: needs both genuine and impostor samples.

## Caveats

- Impostor distances are template-vs-template; live-vs-template impostor distances may differ.
- Two accounts of the same person count as an impostor pair; check the closest pairs the script prints.
- Log samples carry no trial label: an impostor attempt in the logs counts as a genuine reject.
- Samples from the same person are correlated; the effective sample size is closer to the number of people than the number of rows.

![distance distributions](face_threshold_calibration.png)
