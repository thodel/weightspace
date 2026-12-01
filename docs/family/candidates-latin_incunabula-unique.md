| candidate | `reichenau-heldout` CER (Δ, 95 % interval) | `newseye-heldout` CER (Δ, 95 % interval) | `gt-fraktur-heldout` CER (Δ, 95 % interval) | loses abbreviations | qualifies |
|---|---|---|---|---|---|
| unedited | 4.74 % | 28.56 % | 20.13 % | | |
| v1 | 4.72 % (-0.02 [-0.07, +0.04]) | 26.52 % (**-2.04** [-2.22, -1.86]) | 19.70 % (**-0.44** [-0.57, -0.31]) | yes | no |
| v2 | 4.77 % (+0.04 [-0.01, +0.08]) | 27.48 % (**-1.08** [-1.26, -0.92]) | 19.94 % (**-0.19** [-0.30, -0.08]) | no | **yes** |

Abbreviation blocks on `reichenau-heldout`, change of the block's share of CER in points (95 % interval):

| candidate | scope | MUFI (CERberus list, overlay) | Combining Diacritical Marks | Latin Extended-D |
|---|---|---|---|---|
| v1 | all (2614 lines) | **+0.101** [+0.080, +0.124] (342→451) | **+0.041** [+0.012, +0.071] (1507→1551) | +0.007 [+0.000, +0.013] (35→42) |
| v1 | German (163 lines) | +0.039 [-0.013, +0.101] (9→12) | **-0.221** [-0.380, -0.085] (143→126) | +0.000 [+0.000, +0.000] (3→3) |
| v1 | Latin-German (2451 lines) | **+0.106** [+0.083, +0.131] (333→439) | **+0.061** [+0.031, +0.092] (1364→1425) | +0.007 [+0.000, +0.014] (32→39) |
| v2 | all (2614 lines) | +0.009 [-0.002, +0.020] (342→352) | +0.010 [-0.007, +0.028] (1507→1518) | -0.001 [-0.006, +0.003] (35→34) |
| v2 | German (163 lines) | +0.013 [-0.027, +0.063] (9→10) | +0.039 [-0.054, +0.139] (143→146) | +0.000 [+0.000, +0.000] (3→3) |
| v2 | Latin-German (2451 lines) | +0.009 [-0.002, +0.020] (333→342) | +0.008 [-0.009, +0.025] (1364→1372) | -0.001 [-0.006, +0.003] (32→31) |

**Choice by the pre-registered rule:** v2.

Erratum (docs/AUDIT_2026-11-14.md A1): the stored readings of `reichenau-heldout` are re-aggregated on `data/heldout/reichenau-heldout-unique.jsonl`, every line once. No model was read again. The table with the duplicated rows is `candidates-latin_incunabula.md`.
