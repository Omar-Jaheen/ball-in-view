# V4.3 worked examples (test part)

### Crowded box: Blind vs Bergwijn (V4.2 wrong)

Test part, minute 36.2 of the video. Truth **Blind (17)**; 4 candidates; 13 players on screen.

| | V3 | V4.2 | V4.3 |
| --- | --- | --- | --- |
| guess | Blind (17) ✔ | Bergwijn (7) ✘ | Blind (17) ✔ |

**1. V3's score**

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Blind (17) ✔ | 9.9 | 23.6 | -0.59 |
| Bergwijn (7) | 42.6 | 42.9 | -0.80 |

**2. Crowd check:** entry inside a penalty area; 3 on-screen players within 15 m (crowded if in the box or ≥ 4). → CROWDED: factor 0.

**3. Structural voters** (each candidate's own partners on screen within 40 m of the entry)

- Blind (17)'s structural partners: flank Aké (5), Bergwijn (7); line de Jong (21); opponents Diatta (15), Kouyaté (8).
- Bergwijn (7)'s structural partners: flank de Jong (21), Blind (17); line Janssen (18); opponents Kouyaté (8), Koulibaly (3).

| candidate | voter | dist m | weight | company lift (log) | order vote | vote = a·company + b·order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Blind (17) | Diatta (15) | 7 | 0.72 | 1.30 (+0.26) | +1.56 | +1.83 |
| Blind (17) | Aké (5) | 11 | 0.58 | 1.05 (+0.05) | +1.18 | +1.22 |
| Blind (17) | de Jong (21) | 26 | 0.27 | 1.08 (+0.07) | +1.25 | +1.32 |
| Bergwijn (7) | de Jong (21) | 26 | 0.27 | 1.11 (+0.10) | -1.70 | -1.60 |

**4. Agreement:** the 3 nearest structural voters point at Blind (17), Blind (17), Gakpo (8) → factor **0.5**.

**5. Final score** = V3 + u(t) × agreement × crowd × clue (a = 1, b = 1, u_max 2, u_half 5 s)

| candidate | clue | u | added | final |
| --- | ---: | ---: | ---: | ---: |
| Blind (17) | +0.00 | 0.99 | +0.00 | -0.59 |
| Bergwijn (7) | -0.00 | 1.77 | -0.00 | -0.80 |

→ V4.3 says **Blind (17)** (right).

### Blind vs de Jong: the order check

Test part, minute 38.2 of the video. Truth **de Jong (21)**; 5 candidates; 16 players on screen.

| | V3 | V4.2 | V4.3 |
| --- | --- | --- | --- |
| guess | Blind (17) ✘ | Blind (17) ✘ | Blind (17) ✘ |

**1. V3's score**

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| de Jong (21) ✔ | 9.4 | 16.4 | -0.39 |
| Blind (17) | 10.3 | 12.2 | -0.27 |

**2. Crowd check:** entry outside a penalty area; 5 on-screen players within 15 m (crowded if in the box or ≥ 4). → CROWDED: factor 0.

**3. Structural voters** (each candidate's own partners on screen within 40 m of the entry)

- de Jong (21)'s structural partners: flank Aké (5), van Dijk (4); line Blind (17), Berghuis (11); opponents Diatta (15), Gueye (5).
- Blind (17)'s structural partners: flank Aké (5), Bergwijn (7); line de Jong (21); opponents Diatta (15), Kouyaté (8).

| candidate | voter | dist m | weight | company lift (log) | order vote | vote = a·company + b·order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| de Jong (21) | Gueye (5) | 24 | 0.31 | 0.69 (-0.37) | +0.09 | -0.28 |
| Blind (17) | Kouyaté (8) | 10 | 0.60 | 1.22 (+0.20) | +0.09 | +0.28 |
| Blind (17) | Bergwijn (7) | 13 | 0.52 | 1.19 (+0.17) | +1.05 | +1.22 |

**4. Agreement:** the 3 nearest structural voters point at Blind (17), Blind (17), de Jong (21) → factor **0.5**.

**5. Final score** = V3 + u(t) × agreement × crowd × clue (a = 1, b = 1, u_max 2, u_half 5 s)

| candidate | clue | u | added | final |
| --- | ---: | ---: | ---: | ---: |
| de Jong (21) | -0.00 | 0.94 | -0.00 | -0.39 |
| Blind (17) | +0.00 | 1.03 | +0.00 | -0.27 |

→ V4.3 says **Blind (17)** (wrong).

### Diallo vs Sarr: who votes now

Test part, minute 44.5 of the video. Truth **Diallo (22)**; 9 candidates; 7 players on screen.

| | V3 | V4.2 | V4.3 |
| --- | --- | --- | --- |
| guess | Sarr (18) ✘ | Sarr (18) ✘ | Sarr (18) ✘ |

**1. V3's score**

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Diallo (22) ✔ | 24.1 | 16.2 | -0.22 |
| Sarr (18) | 9.8 | 3.8 | -0.17 |

**2. Crowd check:** entry outside a penalty area; 1 on-screen players within 15 m (crowded if in the box or ≥ 4). → not crowded: factor 1.

**3. Structural voters** (each candidate's own partners on screen within 40 m of the entry)

- Diallo (22)'s structural partners: flank Cissé (4), Sarr (18); line Mendy (6); opponents Janssen (18), Dumfries (22).
- Sarr (18)'s structural partners: flank Mendy (6), Diallo (22); line Gueye (5); opponents Ligt (3), Dumfries (22).

| candidate | voter | dist m | weight | company lift (log) | order vote | vote = a·company + b·order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Diallo (22) | Dumfries (22) | 5 | 0.79 | 0.44 (-0.81) | +0.46 | -0.35 |
| Sarr (18) | Dumfries (22) | 5 | 0.79 | 2.02 (+0.70) | -0.57 | +0.14 |
| Sarr (18) | Gueye (5) | 16 | 0.44 | 1.22 (+0.20) | +0.43 | +0.63 |
| Sarr (18) | Ligt (3) | 34 | 0.18 | 1.11 (+0.11) | +0.71 | +0.81 |

**4. Agreement:** the 3 nearest structural voters point at Sarr (18), Mendy (6), Kouyaté (8) → factor **0**.

**5. Final score** = V3 + u(t) × agreement × crowd × clue (a = 1, b = 1, u_max 2, u_half 5 s)

| candidate | clue | u | added | final |
| --- | ---: | ---: | ---: | ---: |
| Diallo (22) | -0.35 | 1.58 | -0.00 | -0.22 |
| Sarr (18) | +0.38 | 0.98 | +0.00 | -0.17 |

→ V4.3 says **Sarr (18)** (wrong).

### V4.3 still wrong (truth just left)

Test part, minute 35.8 of the video. Truth **Aké (5)**; 6 candidates; 9 players on screen.

| | V3 | V4.2 | V4.3 |
| --- | --- | --- | --- |
| guess | Aké (5) ✔ | Aké (5) ✔ | de Jong (21) ✘ |

**1. V3's score**

| candidate | away s | distance to predicted spot m | V3 log score |
| --- | ---: | ---: | ---: |
| Aké (5) ✔ | 3.2 | 2.0 | -0.07 |
| de Jong (21) | 15.6 | 21.9 | -0.45 |

**2. Crowd check:** entry outside a penalty area; 0 on-screen players within 15 m (crowded if in the box or ≥ 4). → not crowded: factor 1.

**3. Structural voters** (each candidate's own partners on screen within 40 m of the entry)

- Aké (5)'s structural partners: flank de Jong (21), Blind (17); line van Dijk (4); opponents Dia (9), Diatta (15).
- de Jong (21)'s structural partners: flank Aké (5), van Dijk (4); line Blind (17), Berghuis (11); opponents Diatta (15), Gueye (5).

| candidate | voter | dist m | weight | company lift (log) | order vote | vote = a·company + b·order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Aké (5) | van Dijk (4) | 17 | 0.43 | – | +0.48 | +0.48 |
| Aké (5) | Dia (9) | 23 | 0.31 | – | +1.48 | +1.48 |
| de Jong (21) | van Dijk (4) | 17 | 0.43 | 1.07 (+0.07) | +0.37 | +0.44 |
| de Jong (21) | Berghuis (11) | 25 | 0.29 | 1.22 (+0.20) | +0.63 | +0.83 |

**4. Agreement:** the 3 nearest structural voters point at Aké (5), Aké (5), de Jong (21) → factor **0.5**.

**5. Final score** = V3 + u(t) × agreement × crowd × clue (a = 1, b = 1, u_max 2, u_half 5 s)

| candidate | clue | u | added | final |
| --- | ---: | ---: | ---: | ---: |
| Aké (5) | +0.90 | 0.00 (gate closed) | +0.00 | -0.07 |
| de Jong (21) | +0.60 | 1.36 | +0.41 | -0.04 |

→ V4.3 says **de Jong (21)** (wrong).
