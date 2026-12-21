# REFIT sensitivity check

## Main finding

DC-NCP increased average coverage over NCP in the highest predicted-demand quarter at all three horizons. Only the one-hour gain for DC-NCP over NCP remained significant at the 5% level under both the original and stricter splits. The six-hour result depends on how the internal boundaries are handled.

## High-demand coverage

Each value is the average difference across 20 held-out households in percentage points. Parentheses give Holm-adjusted p-values. The same 72 paired interval comparisons were adjusted together within each analysis.

| Horizon | Original | Stricter split | Stricter split, original Q4 hours |
| --- | ---: | ---: | ---: |
| 1 h | +3.147 (0.01474) | +2.834 (0.00441) | +2.840 (0.00334) |
| 6 h | +2.270 (0.02587) | +2.532 (0.07837) | +2.958 (0.07028) |
| 24 h | +1.787 (0.05413) | +1.939 (0.06448) | +1.847 (0.05413) |

The stricter split removes any training or error-scale example if its outcome time is at or beyond the first forecast origin of the next partition within that source home. It keeps the original time boundaries, calibration rows, household holdout and target test hours unchanged. The first two columns use the top quarter ranked by each model. The final column uses the original high-demand hours to isolate the effect of changed group membership.

The six-hour gain persists in magnitude. Its adjusted p-value exceeds 0.05 in both sensitivity analyses. The evidence supports reporting the original six-hour finding as sensitive to the split rule. A change in significance does not prove that the two estimates differ significantly. This experiment tests internal development boundaries only. It found no target-household labels in model development.

## Records excluded

| Horizon | Training rows | Scale rows | Test rows kept | Original Q4 hours retained after reranking |
| --- | ---: | ---: | ---: | ---: |
| 1 h | 380 | 377 | 38,630 | 9,179 of 9,663 (94.99%) |
| 6 h | 2,268 | 2,244 | 38,630 | 8,628 of 9,663 (89.29%) |
| 24 h | 8,937 | 8,662 | 38,630 | 8,838 of 9,663 (91.46%) |

Exclusions count uses of training examples across overlapping folds. At the one-hour horizon, boundary cases have a label exactly at the next segment's first origin. The strict check also removes these cases. All 2,280 within-source boundary checks passed after the exclusions.

## Other paired results

- The original split had 8 of 72 significant interval comparisons after Holm adjustment.
- The stricter split had 7 of 72 significant interval comparisons after Holm adjustment.
- The stricter split on the original Q4 hours had 8 of 72 significant interval comparisons after Holm adjustment.

The table below lists every change of decision between the original and stricter split after re-ranking. Each comparison uses the candidate minus the baseline.

| Hours | Comparison | Metric | Original adjusted p | Stricter adjusted p |
| --- | --- | --- | ---: | ---: |
| 1 | AD-CQR vs A-CQR | Q4 coverage | 0.01469 | 0.05444 |
| 6 | DC-NCP vs NCP | Q4 coverage | 0.02587 | 0.07837 |
| 24 | AD-CQR vs A-CQR | Q4 coverage | 0.07028 | 0.01993 |

All eight point RMSE comparisons remained significant under the separate Holm adjustment in both designs.

## External transfer check

The two external transfer fits use the same 6,308 held-out UCI hours. Removing 20 source training and 20 source scale examples left 40,362 calibration examples. The local UCI model already applies strict time boundaries. Its training was unchanged.

| DC-NCP vs NCP on UCI | Q4 gain in percentage points | Pointwise 95% interval, 14-day blocks |
| --- | ---: | ---: |
| Original transfer | +4.185 | 3.127 to 5.341 |
| Stricter transfer | +4.185 | 3.106 to 5.376 |
| Stricter transfer, original Q4 hours | +4.375 | 3.192 to 5.734 |

The reranked transfer Q4 kept 1,447 of 1,577 original hours. The interval estimates use 5,000 paired calendar-block draws. They describe temporal variation in one external home.

## Reproduction checks

- Two threads for REFIT point and scale fitting reproduced all 60 original calibration and test prediction files exactly for the checked numeric arrays. These included point forecasts, scales, both base quantiles and observed outcomes. The independent quantile models used one thread throughout.
- A separate one-thread run gave a six-hour gain of 2.509 points with adjusted p of 0.08355 after purging. It differed from the archived model on some forecasts, so the main comparison uses two threads. The interpretation at six hours is the same.
- All six corrected numerical tables reproduced at the displayed precision. The verification used the archived hourly REFIT readings and the original UCI minute archive. The public REFIT sub-hourly conversion was tested on a synthetic input only.
- The three original reporting corrections remain 82.24% in Table 8 for transferred NCP Q4 coverage, 88.21% in Table 9 for six-hour DC-CQR with eight groups and 89.44% for 24-hour DC-CQR with four groups. The original and stricter analyses are kept separate.

The original protocol remains the study reference. The stricter results are an additional robustness analysis. Overlap among development folds and the single external household limit generalization.
