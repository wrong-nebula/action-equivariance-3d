# Reconstruction at 192 total charged images

Charge two target views, one matched stock reference and 189 proposal images per part. The first seven rounds evaluate 24 edits each. The last round uses the first 21 of the original 24 proposals. All methods follow their original seven-edit prefix exactly and retain identical camera, illumination, texture and finish. Each method is charged both target views, including the unconstrained control. Classifier decisions come from the same primary run.

| Decision source | Bore IoU, strict | Bore IoU, original | Correct, strict | Correct, original |
|---|---:|---:|---:|---:|
| Trained patches | 0.7344 | 0.7347 | 113/128 | 113/128 |
| Seed-99 random patches | 0.7344 | 0.7347 | 113/128 | 113/128 |
| Unconstrained | 0.6374 | 0.6385 | 77/128 | 77/128 |

| Trained patch minus comparator | Mean change in bore IoU [95% group interval] |
|---|---:|
| Seed-99 random patches | +0.0000 [+0.0000, +0.0000] |
| Unconstrained | +0.0970 [+0.0548, +0.1419] |

The two budgets give the same conclusion about trained and random patch weights.

Independent checks on the first two individuals reproduced 6 original final choices when all 24 candidates were restored. Native volume and genus checks passed, and native Boolean bore IoU agreed within 3.6e-08.

[Full intervals](summary.json) · [Native checks](checks.json) · [Selected paths](per_part.json) · [Primary comparison](../REPORT.md)
