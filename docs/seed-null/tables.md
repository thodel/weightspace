### T1. Runs

| run | seed | epochs | best val. acc. (epoch) | last val. acc. | wall time | card 0 used, peak (all tenants) |
|---|---:|---:|---|---:|---:|---:|
| seed1 | 1 | 91 | 0.7146 (88) | 0.714 | 46 min | 37.9 GB |
| seed2 | 2 | 91 | 0.7156 (89) | 0.714 | 33 min | 36.6 GB |
| seed3 | 3 | 91 | 0.7122 (88) | 0.711 | 43 min | 32.9 GB |
| seed4 | 4 | 91 | 0.7122 (84) | 0.711 | 50 min | 36.2 GB |
| seed5 | 5 | 91 | 0.7121 (88) | 0.712 | 52 min | 37.3 GB |

### T2. Weight readings (first model → second; READINGS.md definitions; blank Δ rel. = change of bias[blank] − mean of the other biases)

| pair | conv blocks | LSTM blocks | pooled conv / LSTM | output rows (mean) | blank Δ raw | blank Δ rel. | median move special / frequent | a b c d |
|---|---|---|---|---|---:|---:|---|---|
| parent → seed1 | 0.15–0.24 | 0.15–0.18 | 0.269 / 0.306 | 0.412 | +0.061 | +0.551 | 0.41 / 0.27 | ✓✓✓✓ |
| parent → seed2 | 0.14–0.24 | 0.15–0.18 | 0.271 / 0.306 | 0.412 | +0.061 | +0.540 | 0.41 / 0.27 | ✓✓✓✓ |
| parent → seed3 | 0.15–0.23 | 0.15–0.18 | 0.270 / 0.307 | 0.415 | +0.057 | +0.540 | 0.41 / 0.27 | ✓✓✓✓ |
| parent → seed4 | 0.14–0.23 | 0.15–0.18 | 0.265 / 0.301 | 0.410 | +0.065 | +0.526 | 0.41 / 0.27 | ✓✓✓✓ |
| parent → seed5 | 0.14–0.23 | 0.15–0.18 | 0.269 / 0.305 | 0.410 | +0.065 | +0.539 | 0.41 / 0.27 | ✓✓✓✓ |
| parent → v1 | 0.07–0.12 | 0.06–0.09 | 0.117 / 0.128 | 0.264 | +0.062 | +0.320 | 0.27 / 0.16 | ✓✓✓✓ |
| parent → v2 | 0.14–0.23 | 0.15–0.18 | 0.259 / 0.294 | 0.403 | +0.064 | +0.520 | 0.40 / 0.26 | ✓✓✓✓ |
| **v2 vs run** | | | | | | | | |
| v2 → seed1 | 0.13–0.21 | 0.14–0.15 | 0.241 / 0.283 | 0.135 | -0.003 | +0.031 | 0.11 / 0.15 | ✓✓✗✓ |
| v2 → seed2 | 0.11–0.19 | 0.14–0.15 | 0.239 / 0.281 | 0.144 | -0.003 | +0.020 | 0.12 / 0.15 | ✓✓✗✓ |
| v2 → seed3 | 0.11–0.20 | 0.14–0.16 | 0.242 / 0.281 | 0.130 | -0.007 | +0.020 | 0.10 / 0.15 | ✓✓✗✓ |
| v2 → seed4 | 0.11–0.21 | 0.13–0.15 | 0.238 / 0.277 | 0.131 | +0.001 | +0.006 | 0.11 / 0.15 | ✗✓✗✓ |
| v2 → seed5 | 0.10–0.19 | 0.14–0.15 | 0.239 / 0.280 | 0.126 | +0.001 | +0.019 | 0.10 / 0.15 | ✗✓✗✗ |
| **run vs run** | | | | | | | | |
| seed1 → seed2 | 0.12–0.20 | 0.13–0.16 | 0.241 / 0.280 | 0.134 | +0.000 | -0.011 | 0.12 / 0.15 | ✓✗✗✓ |
| seed1 → seed3 | 0.14–0.20 | 0.13–0.16 | 0.246 / 0.281 | 0.121 | -0.004 | -0.011 | 0.10 / 0.14 | ✓✗✗✓ |
| seed1 → seed4 | 0.12–0.19 | 0.13–0.15 | 0.241 / 0.279 | 0.135 | +0.003 | -0.024 | 0.11 / 0.15 | ✗✗✗✓ |
| seed1 → seed5 | 0.12–0.19 | 0.13–0.15 | 0.242 / 0.279 | 0.124 | +0.003 | -0.012 | 0.10 / 0.15 | ✗✗✗✓ |
| seed2 → seed3 | 0.13–0.19 | 0.13–0.16 | 0.247 / 0.281 | 0.122 | -0.004 | +0.000 | 0.10 / 0.14 | ✓✓✗✓ |
| seed2 → seed4 | 0.10–0.21 | 0.13–0.15 | 0.242 / 0.278 | 0.150 | +0.003 | -0.013 | 0.13 / 0.15 | ✗✗✗✓ |
| seed2 → seed5 | 0.10–0.19 | 0.14–0.15 | 0.241 / 0.280 | 0.136 | +0.003 | -0.000 | 0.11 / 0.15 | ✗✗✗✓ |
| seed3 → seed4 | 0.12–0.19 | 0.13–0.15 | 0.245 / 0.278 | 0.132 | +0.008 | -0.013 | 0.11 / 0.15 | ✗✗✗✓ |
| seed3 → seed5 | 0.11–0.19 | 0.13–0.15 | 0.242 / 0.280 | 0.125 | +0.008 | -0.001 | 0.10 / 0.14 | ✗✗✗✓ |
| seed4 → seed5 | 0.09–0.19 | 0.13–0.15 | 0.241 / 0.278 | 0.126 | -0.000 | +0.013 | 0.10 / 0.14 | ✗✓✗✓ |
| **v1 vs v2, v1 vs run** | | | | | | | | |
| v1 → v2 | 0.10–0.17 | 0.12–0.13 | 0.204 / 0.239 | 0.164 | +0.002 | +0.200 | 0.14 / 0.18 | ✓✓✗✓ |
| v1 → seed1 | 0.12–0.18 | 0.13–0.14 | 0.217 / 0.258 | 0.192 | -0.001 | +0.231 | 0.16 / 0.20 | ✓✓✗✓ |
| v1 → seed2 | 0.11–0.18 | 0.13–0.14 | 0.218 / 0.258 | 0.198 | -0.001 | +0.219 | 0.17 / 0.20 | ✓✓✗✓ |
| v1 → seed3 | 0.11–0.18 | 0.13–0.14 | 0.219 / 0.258 | 0.193 | -0.005 | +0.220 | 0.16 / 0.20 | ✓✓✗✓ |
| v1 → seed4 | 0.10–0.17 | 0.13–0.14 | 0.214 / 0.252 | 0.186 | +0.003 | +0.206 | 0.16 / 0.20 | ✓✓✗✓ |
| v1 → seed5 | 0.10–0.17 | 0.13–0.14 | 0.216 / 0.256 | 0.185 | +0.002 | +0.219 | 0.15 / 0.21 | ✓✓✗✓ |

### T3. Summary of ranges

| quantity | seed vs seed (10 pairs) | v2 vs seed (5) | v1 vs seed (5) | v1 vs v2 | parent → seed (5) | parent → v1 | parent → v2 |
|---|---|---|---|---|---|---|---|
| output rows, mean | 0.121 – 0.150 | 0.126 – 0.144 | 0.185 – 0.198 | 0.164 | 0.410 – 0.415 | 0.264 | 0.403 |
| pooled conv | 0.241 – 0.247 | 0.238 – 0.242 | 0.214 – 0.219 | 0.204 | 0.265 – 0.271 | 0.117 | 0.259 |
| pooled LSTM | 0.278 – 0.281 | 0.277 – 0.283 | 0.252 – 0.258 | 0.239 | 0.301 – 0.307 | 0.128 | 0.294 |
| blank Δ raw | -0.004 – +0.008 | -0.007 – +0.001 | -0.005 – +0.003 | +0.002 | +0.057 – +0.065 | +0.062 | +0.064 |
| blank Δ rel. | -0.024 – +0.013 | +0.006 – +0.031 | +0.206 – +0.231 | +0.200 | +0.526 – +0.551 | +0.320 | +0.520 |
| median rel. move, special rows | 0.10 – 0.13 | 0.10 – 0.12 | 0.15 – 0.17 | 0.14 | 0.41 – 0.41 | 0.27 | 0.40 |
| median rel. move, frequent rows | 0.14 – 0.15 | 0.15 – 0.15 | 0.20 – 0.21 | 0.18 | 0.27 – 0.27 | 0.16 | 0.26 |
| median norm ratio, special rows | 0.99 – 1.00 | 1.00 – 1.01 | 1.07 – 1.08 | 1.07 | 1.23 – 1.24 | 1.15 | 1.23 |
| median bias Δ, special rows | -0.02 – +0.03 | -0.04 – -0.00 | -0.37 – -0.32 | -0.31 | -0.77 – -0.73 | -0.41 | -0.72 |
| criterion (a) norm up (pairs holding: as listed and swapped) | 3 and 7 of 10 | 3 and 2 of 5 | 5 and 0 of 5 | ✓ and ✗ | 5 / 5 | ✓ | ✓ |
| (b) bias down (pairs holding: as listed and swapped) | 2 and 8 of 10 | 5 and 0 of 5 | 5 and 0 of 5 | ✓ and ✗ | 5 / 5 | ✓ | ✓ |
| (c) special moved more (pairs holding: as listed and swapped) | 0 and open of 10 | 0 and open of 5 | 0 and open of 5 | ✗ and open | 5 / 5 | ✓ | ✓ |
| (d) top decile (pairs holding: as listed and swapped) | 10 and open of 10 | 4 and open of 5 | 5 and open of 5 | ✓ and open | 5 / 5 | ✓ | ✓ |
| all four (as listed and swapped) | 0 and open of 10 | 0 and 0 of 5 | 0 and 0 of 5 | ✗ and ✗ | 5 / 5 | ✓ | ✓ |

Orientation. For the columns without a parent the pair has no direction, and (a) and (b) each hold in one of the two orientations by construction (seed vs seed: (a) in 10 of 10 pairs one way or the other, (b) in 10 of 10). (a) and (b) hold together in 1 of 10 seed pairs as listed and in 6 of 10 swapped, 3 and 0 of 5 for v2 vs seed, 5 and 0 of 5 for v1 vs seed. The swapped (a) and (b) are computed from the stored counts as n − count, exact unless a row is tied; the swapped (c) and (d) need the weights and are `open` until `scripts/seed_null_compare.py` is run again.

Top rows by relative move (first of each group): seed1->seed2: " „ ♀ ̅ ♂ ͛; v2->seed1: " „ ♀ ̅ ♂ #; parent->seed1: ͠ ͛ · ü ä §; parent->v2: ͠ ͛ ü · ä §

### T4. Held-out `bern-eval` (545 lines; Hertwig 287; CPU; each model scored once)

| model | CER all | collapsed | CER Hertwig | collapsed (Hertwig) | CER Schlussredaktion | Δ CER vs v2, all [95 % paired] | Δ vs v2, Hertwig [95 % paired] |
|---|---:|---:|---:|---:|---:|---|---|
| parent | 69.48 | 43 | 73.05 | 24 | 66.63 | +41.99 [+40.43, +43.57] | +49.41 [+46.58, +52.16] |
| v1 | 30.37 | 29 | 26.58 | 14 | 33.39 | +2.88 [+2.34, +3.48] | +2.93 [+2.15, +3.73] |
| v2 | 27.49 | 23 | 23.64 | 11 | 30.55 | — | — |
| seed1 | 27.37 | 20 | 23.49 | 13 | 30.45 | -0.12 [-0.61, +0.39] | -0.15 [-0.85, +0.50] |
| seed2 | 27.60 | 21 | 23.30 | 11 | 31.01 | +0.11 [-0.37, +0.61] | -0.34 [-1.03, +0.34] |
| seed3 | 27.65 | 25 | 23.97 | 14 | 30.58 | +0.16 [-0.32, +0.67] | +0.33 [-0.34, +1.00] |
| seed4 | 27.20 | 23 | 23.44 | 10 | 30.19 | -0.29 [-0.77, +0.21] | -0.20 [-0.89, +0.45] |
| seed5 | 27.43 | 26 | 23.29 | 12 | 30.72 | -0.06 [-0.55, +0.47] | -0.35 [-1.06, +0.39] |

Seeds, all lines: mean 27.45, sd 0.18, range 27.20–27.65. Hertwig lines: mean 23.50, sd 0.28, range 23.29–23.97.

### T5. Seed vs seed on the held-out lines (paired Δ CER, point and 95 % interval, points)

| pair | all | Hertwig |
|---|---|---|
| seed1 vs v2 | -0.12 [-0.61, +0.39] | -0.15 [-0.85, +0.50] |
| seed2 vs v2 | +0.11 [-0.37, +0.61] | -0.34 [-1.03, +0.34] |
| seed3 vs v2 | +0.16 [-0.32, +0.67] | +0.33 [-0.34, +1.00] |
| seed4 vs v2 | -0.29 [-0.77, +0.21] | -0.20 [-0.89, +0.45] |
| seed5 vs v2 | -0.06 [-0.55, +0.47] | -0.35 [-1.06, +0.39] |
| seed2 vs seed1 | +0.23 [-0.25, +0.75] | -0.19 [-0.85, +0.51] |
| seed3 vs seed1 | +0.28 [-0.23, +0.81] | +0.48 [-0.15, +1.11] |
| seed4 vs seed1 | -0.17 [-0.65, +0.34] | -0.05 [-0.68, +0.60] |
| seed5 vs seed1 | +0.06 [-0.42, +0.56] | -0.20 [-0.77, +0.40] |
| seed3 vs seed2 | +0.05 [-0.45, +0.56] | +0.67 [+0.05, +1.29] |
| seed4 vs seed2 | -0.40 [-0.90, +0.10] | +0.14 [-0.50, +0.71] |
| seed5 vs seed2 | -0.17 [-0.68, +0.34] | -0.01 [-0.70, +0.68] |
| seed4 vs seed3 | -0.45 [-0.92, +0.03] | -0.53 [-1.17, +0.09] |
| seed5 vs seed3 | -0.22 [-0.71, +0.29] | -0.68 [-1.28, -0.01] |
| seed5 vs seed4 | +0.23 [-0.28, +0.74] | -0.15 [-0.79, +0.50] |
