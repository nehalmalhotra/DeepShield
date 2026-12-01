# Face-match threshold calibration

Generated 2026-12-01T11:31:26+00:00 by `backend/scripts/calibrate_face_threshold.py`.
Report only: the threshold was not changed.

**Verdict: too small to trust.**
- only 12 genuine samples (want 100+ from many people)
- only 3 enrolled users, i.e. 3 independent faces behind the impostor pairs (want 20+)
- the genuine samples come from only 2 enrolled template(s), i.e. that many people (want 10+)

## Samples

- Genuine used: 12 (0 censored at >= 0.60), by source: {'log:GAZE_IDENTITY': 10, 'log:JOIN_VERIFY': 2}
- Genuine samples come from 2 distinct enrolled template(s) (0 samples with no template key)
- Genuine left out (legacy template): 0
- Impostor used: 3 (0 live impostor trials, 3 template pairs from 3 users with a current template)
- Impostor pairs left out (a legacy or unknown template): 12
- Templates in the database: {'unknown': 3, 'current': 3}
- Note: verification_results.csv: no face_match_value column (older layout); skipped
- Note: server-2026-11-30.log: 12 identity distance lines
- Note: server.log: 0 identity distance lines

## FAR / FRR

Match rule: distance < threshold. FRR range = censored samples accepted / rejected. FAR 95% upper is a one-sided bound (rule of three at zero errors).

| threshold | FRR | FRR max | false rejects | FAR | FAR 95% upper | false accepts |
|---|---|---|---|---|---|---|
| 0.40 | 0.0% | 0.0% | 0 | 0.0% | 100.0% | 0 |
| 0.45 | 0.0% | 0.0% | 0 | 0.0% | 100.0% | 0 |
| 0.50 | 0.0% | 0.0% | 0 | 0.0% | 100.0% | 0 |
| 0.55 | 0.0% | 0.0% | 0 | 33.3% | 74.6% | 1 |
| 0.60 | 0.0% | 0.0% | 0 | 100.0% | 100.0% | 3 |
| 0.65 | 0.0% | 0.0% | 0 | 100.0% | 100.0% | 3 |
| 0.70 | 0.0% | 0.0% | 0 | 100.0% | 100.0% | 3 |

## Zero false accepts

Highest threshold with no false accept: 0.5113 (the closest impostor pair). FRR there: 0.0% (0 of 12 genuine rejected).

## Equal error rate

EER ≈ 0.0% at threshold 0.376.

## Caveats

- Impostor distances are template-vs-template; live-vs-template impostor distances may differ.
- Two accounts of the same person count as an impostor pair; check the closest pairs the script prints.
- Log samples carry no trial label: an impostor attempt in the logs counts as a genuine reject.
- Samples from the same person are correlated; the effective sample size is closer to the number of people than the number of rows.

![distance distributions](face_threshold_calibration.png)
