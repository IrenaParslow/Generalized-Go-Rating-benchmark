# GoRank 6.4 Ownership scoring

Version 6.4 uses the unchanged 6.3 scoring formula on an expanded Fox evaluation panel. It replaces the 326 historical Fox games with 929 other historical games. The open panel, thresholds, weights and attribution layer are unchanged. Compare scores within an edition and track.

## One prediction per side

A full model returns (Elo, p_bot). In Fox mode choose one grade from 18k to 9d. Use its fixed Elo from fox_grade.FOX and return zero for p_bot. Grade codes are −17 for 18k, 0 for 1k and 1 through 9 for dan. Use fox_grade.anchor(g) for the corresponding Elo. Do not pass the grade code in place of Elo. If the intended answer is the rank displayed by a product, submit the anchor of that displayed grade.

For compatibility the runner and the grader both map any finite Fox Elo to the nearest anchor. An exact midpoint goes to the weaker rank and out-of-range values map to the end grades. This operation uses only the estimate, never the true label. A model that chooses an expected Elo as its decision rule is assessed on its nearest grade. Every hit, bias, RMSE, slope and correlation uses that same grade. Open-mode Elo remains continuous.

## Fox score

Within a group each represented true grade gets the same mass, each player within that grade gets an equal share, and each appearance shares the player's weight. The grade of the true player is available only to the scorer. Write y for the true grade's Elo, h for the chosen grade's Elo and w for normalized weights.

1. Compute the weighted Pearson correlation r and slope k = Cov(y,h) / Var(y) over all Fox sides. The correlation points use the previous information transform in score.points_r(r, .985). Use zero correlation for a constant prediction.
2. Compute dan and kyu metrics separately. Exact points are 100 times the weighted fraction whose chosen grade equals the reference grade. A one percentage point improvement always earns one additional group exact point. The weighted RMSE is sqrt(sum w(h−y)²). Its points are 100 / (1 + (RMSE / s)²). The earlier reference errors of s = 130 Elo for kyu and 115 Elo for dan now correspond to half credit. This curve is smooth and reaches 100 only at zero error.
3. For both exact and RMSE points, pool the groups using (0.6 sqrt(kyu) + 0.4 sqrt(dan))², preserving the earlier relative emphasis. Combine correlation, pooled RMSE and pooled exact points by the original weighted geometric mean, weights 30%, 20%, 50%. The inherited five-point floor applies to each input of a geometric mean.
4. Multiply this subtotal by max(0, 1 − |1 − k|). A slope of 0.90 or 1.10 costs 10% of the Fox subtotal. The score never stretches the entrant's prediction using the answers. The global slope measures the linear trend and can miss local endpoint bias. Read the separate dan and kyu errors alongside it.
5. Report the raw counts and unweighted rates, grade-weighted rates, and weighted and unweighted RMSE. The dan ±1 and kyu ±1, ±2, ±4 rates remain diagnostics. They do not give extra score for the same hit.

The operator reports paired 95% intervals for full entries against the December 21 Joint application's issued grade. These are descriptive. Within each grade, resample complete games with replacement 4,000 times and compare both systems on the same sampled games. Differences are entry minus reference in hit proportions or Elo. Positive hit differences and negative RMSE differences favor the entrant. Reuse of historical games limits generalization. The intervals account for paired sides but do not adjust for multiple comparisons or prior model selection.

## Overall score

Combine professional 30%, Fox 25%, engine 15%, extrapolation 10%, ordering 10% and detection 10% by weighted geometric mean with a five-point floor. Multiply by 0.90 + 0.10 Q, where Q is the average of professional and engine mean gap credits. For reference gap g with |g| ≥ 100 and predicted gap z, credit is max(0, 1 − |z − g| / |g|). Keep full precision. Same-grade Fox games have no pair term. The router track fixes all strength estimates and switches the open branch at p_bot ≥ 0.50. Compare router entries to the same-input router.

The Python implementation is authoritative. Run `python -B test_fox.py` in the development or verification folder for synthetic regression checks. A label oracle with correct source probabilities scores 100.
