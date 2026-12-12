# 2026 shadow-mode scorecard

_Generated 2026-12-12T20:10:31Z from 10 graded week file(s): 3, 4, 5, 6, 7, 8, 10, 11, 12, 13. Paper trading only -- no real money.
Rules: `docs/PHASE10_PREREG.md`. Regenerated from the graded files; the logged predictions are never edited._

## How to read this

- **Champion** is the frozen deployment model (LR-tuned, trained 2002-2025). Its paper bets are the
  official record. **Challenger** is the same frozen model with a sigmoid probability calibrator (fit
  out-of-fold on 2021-2025) that corrects its home-win bias; its bets are hypothetical and exist for the
  midseason comparison.
- **Home baseline** always picks the home team. **Vegas favorite** is the side favored by the spread in
  the snapshot the prediction was logged against; **Vegas implied** is the vig-free moneyline probability
  from that same snapshot.
- **Accuracy**: share of games picked correctly. **Log loss**: penalises confident wrong probabilities;
  lower is better; ~0.693 is a coin flip. **Brier**: mean squared error of the probability; lower is
  better; 0.25 is a coin flip.
- **Units / ROI**: profit from flat 1-unit paper bets at the logged moneyline (vig included); ROI =
  units / units staked (void ties excluded).
- **Bet CLV**: how much the vig-free implied probability of the side bet moved between the prediction
  snapshot and the **last pre-kickoff snapshot** (not the true close). Positive = the market moved
  toward the bet. **Line move -> model**: the same movement for every game, signed toward the model's view.
- **Value call**: an official paper bet with an edge of at least 11 points (★) or 16 points (★★). A display
  label (Amendment 8); every other paper bet is a paper bet only.
- **Small samples mislead.** A season is ~270 games; this rule bets only a fraction of them. With 50
  bets, a ROI 95% interval is roughly +/-25 points wide, so a hot or cold streak says almost nothing.
  CLV is the less noisy signal, and it is the only one the pre-registered verdict accepts as evidence.
  Every number below comes with its 95% interval; read the interval, not the point estimate.
- Ties are excluded from accuracy / log loss / Brier and are void (0 units) for bets. Pending games
  (no final score yet) are excluded everywhere and counted.

Games logged: 133 (decided 132, tie 1, pending 0).

## Cumulative -- prediction quality

| Predictor | n | Accuracy [95% CI] | Log loss [95% CI] | Brier [95% CI] |
|---|---:|---|---|---|
| Champion | 132 | 82/132 = 0.621 [0.536, 0.699] | 0.629 [0.573, 0.685] | 0.221 [0.195, 0.247] |
| Challenger | 132 | 82/132 = 0.621 [0.536, 0.699] | 0.629 [0.580, 0.679] | 0.221 [0.197, 0.244] |
| Home baseline | 132 | 69/132 = 0.523 [0.438, 0.606] | – | – |
| Vegas favorite (prediction snapshot) | 132 | 83/132 = 0.629 [0.544, 0.706] | – | – |
| Vegas implied (prediction snapshot) | 132 | – | 0.641 [0.576, 0.706] | 0.226 [0.197, 0.255] |

## Paper bets (4-point rule, pre-registered)

| Model | Bets (home) | W-L-Void (pending) | Units | ROI [95% CI] | Mean bet CLV [95% CI] (n, excluded) | One-sided p (CLV>0) | Line move -> model [95% CI] (n) |
|---|---:|---|---:|---|---|---:|---|
| Champion | 89 (54) | 43-45-1 (0) | +14.79 | 0.168 [-0.136, 0.472] | 0.0017 [-0.0091, 0.0124] (n=36, excl 53) | 0.3757 | 0.0042 [-0.0042, 0.0126] (n=58) |
| Challenger | 90 (46) | 41-48-1 (0) | +15.40 | 0.173 [-0.143, 0.489] | 0.0026 [-0.0088, 0.0141] (n=41, excl 49) | 0.3218 | 0.0037 [-0.0048, 0.0121] (n=58) |
| Official record (bet_status = official) | 89 (54) | 43-45-1 (0) | +14.79 | 0.168 [-0.136, 0.472] | 0.0017 [-0.0091, 0.0124] (n=36, excl 53) | 0.3757 | – |

`Bets (home)` shows how many bets were on the home side: both models carry the known home-win bias (Phase 8 negative calibration intercepts), so a home-heavy bet mix is expected.

## Paper bets by tier (DESCRIPTIVE ONLY)

This breakdown is descriptive only. It cannot change the season-end verdict (Section 4), the paper-bet threshold, or the checkpoint decision. Its purpose: if the model carries real information, larger edges should perform better; a flat or non-monotonic pattern indicates edges are mostly model error. Small per-tier samples are expected and will be labelled. Amendment 8 replaced Section 3's edge-size buckets with these Amendment 7 tiers.

Edge = model probability minus vig-free implied probability for the side bet, at the prediction snapshot. ROI = units per unit staked on settled bets.

| Model | Tier (edge) | Bets | W-L (void, pending) | Units | ROI [95% CI] | Mean bet CLV [95% CI] (n) | Sample |
|---|---|---:|---|---:|---|---|---|
| champion | Non-starred [0.04, 0.11) | 56 | 27-28 (1, 0) | +5.01 | 0.091 [-0.279, 0.461] | -0.0064 [-0.0179, 0.0051] (n=21) |  |
| champion | ★ [0.11, 0.16) | 18 | 8-10 (0, 0) | +1.02 | 0.057 [-0.626, 0.740] | -0.0024 [-0.0179, 0.0132] (n=7) | small sample (n<30) |
| champion | ★★ [0.16+) | 15 | 8-7 (0, 0) | +8.76 | 0.584 [-0.382, 1.551] | 0.0265 [-0.0114, 0.0644] (n=8) | small sample (n<30) |
| challenger | Non-starred [0.04, 0.11) | 58 | 28-29 (1, 0) | +8.90 | 0.156 [-0.224, 0.537] | -0.0035 [-0.0172, 0.0101] (n=27) |  |
| challenger | ★ [0.11, 0.16) | 19 | 6-13 (0, 0) | -2.69 | -0.142 [-0.833, 0.549] | -0.0014 [-0.0178, 0.0149] (n=6) | small sample (n<30) |
| challenger | ★★ [0.16+) | 13 | 7-6 (0, 0) | +9.19 | 0.707 [-0.395, 1.809] | 0.0265 [-0.0114, 0.0644] (n=8) | small sample (n<30) |

## Value calls (★ and ★★), wins over expected, and toss-ups (DESCRIPTIVE ONLY)

Descriptive only (Amendments 6, 7 and 8). Nothing here changes the paper-bet rule, the checkpoint or the season-end verdict, which rests on the CLV of all official paper bets. A **value call** is an official paper bet with an edge of at least 0.11 (Amendment 8): ★ = [0.11, 0.16), ★★ = 0.16 and above. Every week from week 3 is counted this way. The remaining paper bets, [0.04, 0.11), are not value calls. **WOE** (wins over expected) = wins minus **Vegas expected**, the sum of the vig-free implied probability of each bet's side, over graded bets with pushes excluded. **Model expected** = the sum of the bets' edges: the WOE the model's own probabilities predicted. A toss-up is a game whose champion favorite is at 0.55 or below; accuracy follows the usual convention (ties excluded).

| Official paper bets | Logged | W-L (push, pending) | n (graded, no push) | Won | Vegas expected | Model expected | WOE | WOE per bet | Model expected per bet |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| All paper bets (4-point rule) | 89 | 43-45 (1, 0) | 88 | 43 | 36.690 | 9.224 | +6.310 | +0.0717 | +0.1048 |
| Non-starred [0.04, 0.11) | 56 | 27-28 (1, 0) | 55 | 27 | 24.320 | 4.000 | +2.680 | +0.0487 | +0.0727 |
| Value calls (★ + ★★) | 33 | 16-17 (0, 0) | 33 | 16 | 12.370 | 5.224 | +3.630 | +0.1100 | +0.1583 |
| ★ [0.11, 0.16) | 18 | 8-10 (0, 0) | 18 | 8 | 7.175 | 2.309 | +0.825 | +0.0458 | +0.1283 |
| ★★ [0.16+) | 15 | 8-7 (0, 0) | 15 | 8 | 5.195 | 2.915 | +2.805 | +0.1870 | +0.1944 |

| Champion picks | Logged | Accuracy [95% CI] |
|---|---:|---|
| Confident (favorite > 0.55) | 106 | 69/105 = 0.657 [0.562, 0.741] |
| Toss-up (favorite <= 0.55) | 27 | 13/27 = 0.481 [0.307, 0.660] |
| All picks | 133 | 82/132 = 0.621 [0.536, 0.699] |

## Weekly

| Week | Model | n | Acc | Log loss | Brier | Home acc | Vegas fav acc | Bets | Units | Mean bet CLV (n) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3 | champion | 16 | 0.625 | 0.6728 | 0.2400 | 0.688 | 0.500 | 11 | +3.22 | – (0) |
| 3 | challenger | 16 | 0.625 | 0.6732 | 0.2404 | 0.688 | 0.500 | 9 | +3.92 | – (0) |
| 4 | champion | 16 | 0.625 | 0.5955 | 0.2077 | 0.500 | 0.562 | 11 | +1.20 | – (0) |
| 4 | challenger | 16 | 0.625 | 0.5975 | 0.2070 | 0.500 | 0.562 | 10 | +3.18 | – (0) |
| 5 | champion | 14 | 0.643 | 0.5661 | 0.1902 | 0.357 | 0.643 | 10 | +8.18 | – (0) |
| 5 | challenger | 14 | 0.714 | 0.5712 | 0.1918 | 0.357 | 0.643 | 11 | +7.18 | – (0) |
| 6 | champion | 14 | 0.500 | 0.7377 | 0.2711 | 0.429 | 0.643 | 11 | +2.45 | – (0) |
| 6 | challenger | 14 | 0.500 | 0.7173 | 0.2621 | 0.429 | 0.643 | 10 | +3.45 | – (0) |
| 7 | champion | 14 | 0.571 | 0.7120 | 0.2567 | 0.357 | 0.714 | 9 | -3.06 | -0.0052 (8) |
| 7 | challenger | 14 | 0.571 | 0.6990 | 0.2513 | 0.357 | 0.714 | 9 | +0.48 | -0.0093 (8) |
| 8 | champion | 1 | 0.000 | 1.0649 | 0.4293 | 0.000 | 0.000 | 1 | -1.00 | – (0) |
| 8 | challenger | 1 | 0.000 | 0.9916 | 0.3957 | 0.000 | 0.000 | 0 | +0.00 | – (0) |
| 10 | champion | 14 | 0.643 | 0.6257 | 0.2207 | 0.286 | 0.643 | 5 | -3.77 | -0.0073 (4) |
| 10 | challenger | 14 | 0.571 | 0.6200 | 0.2177 | 0.286 | 0.643 | 5 | -3.77 | -0.0073 (4) |
| 11 | champion | 13 | 0.769 | 0.5158 | 0.1710 | 0.923 | 0.692 | 8 | -0.23 | 0.0062 (8) |
| 11 | challenger | 13 | 0.769 | 0.5375 | 0.1789 | 0.923 | 0.692 | 9 | -2.85 | -0.0011 (9) |
| 12 | champion | 16 | 0.625 | 0.5657 | 0.1920 | 0.500 | 0.688 | 12 | +5.51 | 0.0070 (10) |
| 12 | challenger | 16 | 0.625 | 0.5715 | 0.1935 | 0.500 | 0.688 | 16 | +1.51 | 0.0150 (14) |
| 13 | champion | 14 | 0.643 | 0.6395 | 0.2258 | 0.714 | 0.643 | 11 | +2.30 | 0.0020 (6) |
| 13 | challenger | 14 | 0.643 | 0.6491 | 0.2299 | 0.714 | 0.643 | 11 | +2.30 | 0.0020 (6) |

## Midseason checkpoint (weeks 4-9)

Rule (pre-registered): the challenger replaces the champion for the rest of the season ONLY if its mean per-game log loss over the checkpoint window (weeks 4-9) is lower by more than 0.010 (mean challenger - champion < -0.010) AND a one-sided paired t-test on per-game log loss gives p < 0.05 (Phase 8's rule). Otherwise the champion continues and the comparison is recorded. The comparison's main value is informing the 2027 model.

Evaluable (Amendment 4) once every window week is fully graded or is a documented missed week (no prediction file, every kickoff past); a missed week contributes 0 games and a partially missed week only its predicted games.

| Week | Scheduled | Predicted | Paired (decided) | Status |
|---:|---:|---:|---:|---|
| 4 | 16 | 16 | 16 | graded |
| 5 | 15 | 15 | 14 | graded |
| 6 | 14 | 14 | 14 | graded |
| 7 | 14 | 14 | 14 | graded |
| 8 | 14 | 1 | 1 | graded |
| 9 | 15 | 0 | 0 | missed (no prediction file, every kickoff past) |

Planned window: 88 games; paired games actually graded for both models: n = 59.

Mean per-game log loss: champion 0.65786, challenger 0.65046; mean difference (challenger - champion) = -0.00740; one-sided paired t p = 0.1087.

**Decision: NO SWAP -- champion continues.**

## Season-end betting verdict (PROVISIONAL -- the verdict is only taken at season end)

Rule (pre-registered): "evidence of an edge" ONLY if the official mean bet CLV > 0 with a one-sided t-test p < 0.05; the units ROI 95% CI is reported alongside. ROI alone never counts as evidence.

Official bets with measured CLV: n = 36; mean CLV = 0.0017 [-0.0091, 0.0124]; one-sided p = 0.3757. Units ROI = 0.168 [-0.136, 0.472].

**No evidence of an edge** under the rule (as of the games graded so far).
