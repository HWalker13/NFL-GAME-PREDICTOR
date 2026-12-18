# 2026 shadow-mode scorecard

_Generated 2026-12-18T21:16:35Z from 11 graded week file(s): 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14. Paper trading only -- no real money.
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

Games logged: 148 (decided 147, tie 1, pending 0).

## Cumulative -- prediction quality

| Predictor | n | Accuracy [95% CI] | Log loss [95% CI] | Brier [95% CI] |
|---|---:|---|---|---|
| Champion | 147 | 92/147 = 0.626 [0.545, 0.700] | 0.624 [0.572, 0.676] | 0.219 [0.195, 0.243] |
| Challenger | 147 | 92/147 = 0.626 [0.545, 0.700] | 0.625 [0.579, 0.671] | 0.218 [0.197, 0.240] |
| Home baseline | 147 | 77/147 = 0.524 [0.443, 0.603] | – | – |
| Vegas favorite (prediction snapshot) | 147 | 93/147 = 0.633 [0.552, 0.706] | – | – |
| Vegas implied (prediction snapshot) | 147 | – | 0.630 [0.570, 0.690] | 0.221 [0.194, 0.248] |

## Paper bets (4-point rule, pre-registered)

| Model | Bets (home) | W-L-Void (pending) | Units | ROI [95% CI] | Mean bet CLV [95% CI] (n, excluded) | One-sided p (CLV>0) | Line move -> model [95% CI] (n) |
|---|---:|---|---:|---|---|---:|---|
| Champion | 97 (58) | 45-51-1 (0) | +10.65 | 0.111 [-0.174, 0.396] | 0.0019 [-0.0070, 0.0109] (n=43, excl 54) | 0.3326 | 0.0036 [-0.0033, 0.0104] (n=72) |
| Challenger | 99 (49) | 44-54-1 (0) | +12.71 | 0.130 [-0.164, 0.424] | 0.0021 [-0.0075, 0.0117] (n=49, excl 50) | 0.3332 | 0.0030 [-0.0039, 0.0098] (n=72) |
| Official record (bet_status = official) | 97 (58) | 45-51-1 (0) | +10.65 | 0.111 [-0.174, 0.396] | 0.0019 [-0.0070, 0.0109] (n=43, excl 54) | 0.3326 | – |

`Bets (home)` shows how many bets were on the home side: both models carry the known home-win bias (Phase 8 negative calibration intercepts), so a home-heavy bet mix is expected.

## Paper bets by tier (DESCRIPTIVE ONLY)

This breakdown is descriptive only. It cannot change the season-end verdict (Section 4), the paper-bet threshold, or the checkpoint decision. Its purpose: if the model carries real information, larger edges should perform better; a flat or non-monotonic pattern indicates edges are mostly model error. Small per-tier samples are expected and will be labelled. Amendment 8 replaced Section 3's edge-size buckets with these Amendment 7 tiers.

Edge = model probability minus vig-free implied probability for the side bet, at the prediction snapshot. ROI = units per unit staked on settled bets.

| Model | Tier (edge) | Bets | W-L (void, pending) | Units | ROI [95% CI] | Mean bet CLV [95% CI] (n) | Sample |
|---|---|---:|---|---:|---|---|---|
| champion | Non-starred [0.04, 0.11) | 62 | 29-32 (1, 0) | +2.87 | 0.047 [-0.295, 0.389] | -0.0038 [-0.0128, 0.0052] (n=27) |  |
| champion | ★ [0.11, 0.16) | 19 | 8-11 (0, 0) | +0.02 | 0.001 [-0.653, 0.655] | -0.0032 [-0.0164, 0.0100] (n=8) | small sample (n<30) |
| champion | ★★ [0.16+) | 16 | 8-8 (0, 0) | +7.76 | 0.485 [-0.438, 1.408] | 0.0265 [-0.0114, 0.0644] (n=8) | small sample (n<30) |
| challenger | Non-starred [0.04, 0.11) | 65 | 31-33 (1, 0) | +8.21 | 0.128 [-0.221, 0.478] | -0.0027 [-0.0136, 0.0082] (n=34) |  |
| challenger | ★ [0.11, 0.16) | 20 | 6-14 (0, 0) | -3.69 | -0.185 [-0.844, 0.475] | -0.0026 [-0.0160, 0.0108] (n=7) | small sample (n<30) |
| challenger | ★★ [0.16+) | 14 | 7-7 (0, 0) | +8.19 | 0.585 [-0.461, 1.631] | 0.0265 [-0.0114, 0.0644] (n=8) | small sample (n<30) |

## Value calls (★ and ★★), wins over expected, and toss-ups (DESCRIPTIVE ONLY)

Descriptive only (Amendments 6, 7 and 8). Nothing here changes the paper-bet rule, the checkpoint or the season-end verdict, which rests on the CLV of all official paper bets. A **value call** is an official paper bet with an edge of at least 0.11 (Amendment 8): ★ = [0.11, 0.16), ★★ = 0.16 and above. Every week from week 3 is counted this way. The remaining paper bets, [0.04, 0.11), are not value calls. **WOE** (wins over expected) = wins minus **Vegas expected**, the sum of the vig-free implied probability of each bet's side, over graded bets with pushes excluded. **Model expected** = the sum of the bets' edges: the WOE the model's own probabilities predicted. A toss-up is a game whose champion favorite is at 0.55 or below; accuracy follows the usual convention (ties excluded).

| Official paper bets | Logged | W-L (push, pending) | n (graded, no push) | Won | Vegas expected | Model expected | WOE | WOE per bet | Model expected per bet |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| All paper bets (4-point rule) | 97 | 45-51 (1, 0) | 96 | 45 | 39.578 | 10.063 | +5.422 | +0.0565 | +0.1048 |
| Non-starred [0.04, 0.11) | 62 | 29-32 (1, 0) | 61 | 29 | 26.785 | 4.408 | +2.215 | +0.0363 | +0.0723 |
| Value calls (★ + ★★) | 35 | 16-19 (0, 0) | 35 | 16 | 12.794 | 5.655 | +3.206 | +0.0916 | +0.1616 |
| ★ [0.11, 0.16) | 19 | 8-11 (0, 0) | 19 | 8 | 7.285 | 2.444 | +0.715 | +0.0377 | +0.1286 |
| ★★ [0.16+) | 16 | 8-8 (0, 0) | 16 | 8 | 5.509 | 3.211 | +2.491 | +0.1557 | +0.2007 |

| Champion picks | Logged | Accuracy [95% CI] |
|---|---:|---|
| Confident (favorite > 0.55) | 119 | 77/118 = 0.653 [0.563, 0.732] |
| Toss-up (favorite <= 0.55) | 29 | 15/29 = 0.517 [0.344, 0.686] |
| All picks | 148 | 92/147 = 0.626 [0.545, 0.700] |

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
| 14 | champion | 15 | 0.667 | 0.5776 | 0.1972 | 0.533 | 0.667 | 8 | -4.14 | 0.0032 (7) |
| 14 | challenger | 15 | 0.667 | 0.5847 | 0.1995 | 0.533 | 0.667 | 9 | -2.69 | -0.0008 (8) |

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

Official bets with measured CLV: n = 43; mean CLV = 0.0019 [-0.0070, 0.0109]; one-sided p = 0.3326. Units ROI = 0.111 [-0.174, 0.396].

**No evidence of an edge** under the rule (as of the games graded so far).
