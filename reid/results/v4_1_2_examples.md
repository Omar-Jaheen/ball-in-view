# V4.1 / V4.2 worked examples (test part)

### Diallo vs Sarr (Diallo away 24 s)

Test part, minute 44.5 of the video. A Senegal player comes back in; the truth is **Diallo (22)**. 9 candidates, 7 players on screen.

| answer | V3 | V4 | V4.1 | V4.2 |
| --- | --- | --- | --- | --- |
| guess | Sarr (18) ✘ | Diallo (22) ✔ | Sarr (18) ✘ | Sarr (18) ✘ |

**Step 1, V3's score** (closeness to the predicted spot × heatmap^w, in logs):

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Diallo (22) ✔ | 24.1 | 16.2 | -0.22 |
| Sarr (18) | 9.8 | 3.8 | -0.17 |

**V4.1 (partner maps, 5 nearest voters)**

| voter | dist m | Diallo (22): weight / offset / vote | Sarr (18): weight / offset / vote | points at |
| --- | ---: | --- | --- | --- |
| Dumfries (22) | 5 | 0.61 / (+5, +1) / +3.16 | 0.58 / (+5, +1) / +2.76 | Diallo (22) |
| Gueye (5) | 16 | 0.32 / (+16, -3) / +1.91 | 0.37 / (+16, -3) / -0.12 | Mendy (6) |
| de Jong (21) | 18 | 0.26 / (+17, -3) / +1.37 | 0.31 / (+17, -3) / -0.37 | Koulibaly (3) |
| Dia (9) | 25 | 0.20 / (+23, -10) / +1.68 | 0.24 / (+23, -10) / +0.28 | – |
| van Dijk (4) | 25 | 0.17 / (+23, -10) / +2.44 | 0.21 / (+23, -10) / +2.15 | – |

Agreement of the 3 nearest voters: Diallo (22), Mendy (6), Koulibaly (3) → factor **0**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Diallo (22) | +2.34 | 0.079 | +0.000 | -0.22 |
| Sarr (18) | +1.15 | 0.049 | +0.000 | -0.17 |

→ V4.1 says **Sarr (18)** (wrong).


**V4.2 (zone company)**

Entry zone: column 5 of 9 (left to right), row 1 of 4 (bottom to top). Voters = on-screen players within 20 m of the entry, nearest 5.

| voter | dist m | weight | Diallo (22): frames near him (C) / his frames in zone (N) / typical / lift / vote | Sarr (18): frames near him (C) / his frames in zone (N) / typical / lift / vote | points at |
| --- | ---: | ---: | --- | --- | --- |
| Dumfries (22) | 5 | 0.79 | 72 / 576 / 0.32 / 0.44 / -0.81 | 760 / 1165 / 0.32 / 2.02 / +0.70 | Sarr (18) |
| Gueye (5) | 16 | 0.44 | 33 / 576 / 0.28 / 0.27 / -1.30 | 394 / 1165 / 0.28 / 1.22 / +0.20 | Mendy (6) |
| de Jong (21) | 18 | 0.42 | 0 / 576 / 0.17 / 0.08 / -2.53 | 111 / 1165 / 0.17 / 0.59 / -0.53 | Mendy (6) |

Agreement of the 3 nearest voters: Sarr (18), Mendy (6), Mendy (6) → factor **0.5**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Diallo (22) | -1.37 | 1.120 | -0.770 | -0.99 |
| Sarr (18) | +0.26 | 0.486 | +0.063 | -0.11 |

→ V4.2 says **Sarr (18)** (wrong).

### Diallo vs Diatta (Diallo away 3 s)

Test part, minute 35.8 of the video. A Senegal player comes back in; the truth is **Diallo (22)**. 7 candidates, 10 players on screen.

| answer | V3 | V4 | V4.1 | V4.2 |
| --- | --- | --- | --- | --- |
| guess | Diallo (22) ✔ | Diatta (15) ✘ | Diallo (22) ✔ | Diallo (22) ✔ |

**Step 1, V3's score** (closeness to the predicted spot × heatmap^w, in logs):

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Diallo (22) ✔ | 3.4 | 1.7 | -0.08 |
| Diatta (15) | 16.6 | 24.3 | -0.41 |

**V4.1 (partner maps, 5 nearest voters)**

| voter | dist m | Diallo (22): weight / offset / vote | Diatta (15): weight / offset / vote | points at |
| --- | ---: | --- | --- | --- |
| Aké (5) | 8 | 0.38 / (+6, -5) / +2.22 | 0.57 / (+6, -5) / +2.67 | Gueye (5) |
| van Dijk (4) | 14 | 0.30 / (+7, +12) / +0.43 | 0.41 / (+7, +12) / +2.56 | Diatta (15) |
| Berghuis (11) | 17 | 0.33 / (-8, +15) / -0.58 | 0.39 / (-8, +15) / +2.62 | Diatta (15) |
| Dia (9) | 18 | 0.28 / (+3, +18) / +0.32 | 0.35 / (+3, +18) / +2.98 | – |
| Mendy (6) | 22 | 0.29 / (-11, +19) / -3.68 | 0.29 / (-11, +19) / +3.21 | – |

Agreement of the 3 nearest voters: Gueye (5), Diatta (15), Diatta (15) → factor **0.5**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Diallo (22) | -0.12 | 0.000 (gate closed: < 5 s) | -0.000 | -0.08 |
| Diatta (15) | +2.77 | 0.070 | +0.097 | -0.31 |

→ V4.1 says **Diallo (22)** (right).


**V4.2 (zone company)**

Entry zone: column 3 of 9 (left to right), row 2 of 4 (bottom to top). Voters = on-screen players within 20 m of the entry, nearest 5.

| voter | dist m | weight | Diallo (22): frames near him (C) / his frames in zone (N) / typical / lift / vote | Diatta (15): frames near him (C) / his frames in zone (N) / typical / lift / vote | points at |
| --- | ---: | ---: | --- | --- | --- |
| Aké (5) | 8 | 0.67 | 95 / 507 / 0.43 / 0.49 / -0.72 | 118 / 169 / 0.43 / 1.49 / +0.40 | Diatta (15) |
| van Dijk (4) | 14 | 0.50 | 137 / 507 / 0.68 / 0.45 / -0.79 | 169 / 169 / 0.68 / 1.37 / +0.31 | Diatta (15) |
| Berghuis (11) | 17 | 0.42 | 123 / 507 / 0.61 / 0.45 / -0.79 | 128 / 169 / 0.61 / 1.19 / +0.17 | Gueye (5) |
| Dia (9) | 18 | 0.40 | 197 / 507 / 0.68 / 0.61 / -0.49 | 154 / 169 / 0.68 / 1.26 / +0.23 | – |

Agreement of the 3 nearest voters: Diatta (15), Diatta (15), Gueye (5) → factor **0.5**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Diallo (22) | -0.71 | 0.000 (gate closed: < 5 s) | -0.000 | -0.08 |
| Diatta (15) | +0.30 | 0.871 | +0.129 | -0.28 |

→ V4.2 says **Diallo (22)** (right).

### V4.2 wrong, V4.1 right

Test part, minute 36.2 of the video. A Netherlands player comes back in; the truth is **Blind (17)**. 4 candidates, 13 players on screen.

| answer | V3 | V4 | V4.1 | V4.2 |
| --- | --- | --- | --- | --- |
| guess | Blind (17) ✔ | Blind (17) ✔ | Blind (17) ✔ | Bergwijn (7) ✘ |

**Step 1, V3's score** (closeness to the predicted spot × heatmap^w, in logs):

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Blind (17) ✔ | 9.9 | 23.6 | -0.59 |
| Bergwijn (7) | 42.6 | 42.9 | -0.80 |

**V4.1 (partner maps, 5 nearest voters)**

| voter | dist m | Blind (17): weight / offset / vote | Bergwijn (7): weight / offset / vote | points at |
| --- | ---: | --- | --- | --- |
| Diatta (15) | 7 | 0.68 / (-4, +5) / +3.06 | 0.55 / (-4, +5) / +1.40 | Blind (17) |
| Aké (5) | 11 | 0.51 / (+2, +11) / +3.04 | 0.38 / (+2, +11) / -0.24 | Blind (17) |
| Noppert (23) | 12 | 0.24 / (+10, +6) / +2.58 | 0.15 / (+10, +6) / +0.60 | Blind (17) |
| Ligt (3) | 16 | 0.34 / (-2, +16) / +2.07 | 0.28 / (-2, +16) / -0.42 | – |
| Dia (9) | 19 | 0.34 / (-2, +19) / +2.64 | 0.27 / (-2, +19) / -0.73 | – |

Agreement of the 3 nearest voters: Blind (17), Blind (17), Blind (17) → factor **1**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Blind (17) | +2.77 | 0.050 | +0.138 | -0.45 |
| Bergwijn (7) | +0.28 | 0.088 | +0.025 | -0.78 |

→ V4.1 says **Blind (17)** (right).


**V4.2 (zone company)**

Entry zone: column 2 of 9 (left to right), row 3 of 4 (bottom to top). Voters = on-screen players within 20 m of the entry, nearest 5.

| voter | dist m | weight | Blind (17): frames near him (C) / his frames in zone (N) / typical / lift / vote | Bergwijn (7): frames near him (C) / his frames in zone (N) / typical / lift / vote | points at |
| --- | ---: | ---: | --- | --- | --- |
| Diatta (15) | 7 | 0.72 | 875 / 1006 / 0.66 / 1.30 / +0.26 | 496 / 496 / 0.66 / 1.47 / +0.38 | Bergwijn (7) |
| Aké (5) | 11 | 0.58 | 996 / 1006 / 0.94 / 1.05 / +0.05 | 496 / 496 / 0.94 / 1.06 / +0.05 | Bergwijn (7) |
| Noppert (23) | 12 | 0.56 | 694 / 1006 / 0.74 / 0.94 / -0.07 | 469 / 496 / 0.74 / 1.25 / +0.23 | Bergwijn (7) |
| Ligt (3) | 16 | 0.44 | 621 / 1006 / 0.79 / 0.79 / -0.24 | 496 / 496 / 0.79 / 1.24 / +0.21 | – |
| Dia (9) | 19 | 0.39 | 858 / 1006 / 0.89 / 0.96 / -0.04 | 496 / 496 / 0.89 / 1.11 / +0.10 | – |

Agreement of the 3 nearest voters: Bergwijn (7), Bergwijn (7), Bergwijn (7) → factor **1**.

| candidate | clue (log) | u (time gate) | u × agreement × clue | final log score |
| --- | ---: | ---: | ---: | ---: |
| Blind (17) | +0.02 | 0.496 | +0.011 | -0.58 |
| Bergwijn (7) | +0.21 | 1.430 | +0.301 | -0.50 |

→ V4.2 says **Bergwijn (7)** (wrong).
