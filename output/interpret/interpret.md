# Attention interpretation: mortality, codeattn, seed 42

Test split: 4500 admissions, 193 deaths. Mean attention is the attention mass a code receives in an admission, averaged over the admissions of the group that contain it; only codes in at least 20 admissions of the group are listed.

## True deaths: top 15 codes by mean attention

| rank | type | code | mean attention | samples |
|---|---|---|---|---|
| 1 | drugs | 00409606211 | 0.2048 | 32 |
| 2 | drugs | 00703115303 | 0.0902 | 34 |
| 3 | procedures | 966 | 0.0879 | 34 |
| 4 | drugs | 00338004904 | 0.0802 | 109 |
| 5 | conditions | 99592 | 0.0794 | 25 |
| 6 | drugs | 00338001731 | 0.0790 | 42 |
| 7 | procedures | 3891 | 0.0747 | 26 |
| 8 | procedures | 9671 | 0.0685 | 86 |
| 9 | conditions | 0389 | 0.0567 | 33 |
| 10 | conditions | 2762 | 0.0545 | 23 |
| 11 | drugs | 00409176230 | 0.0503 | 55 |
| 12 | drugs | 00517090125 | 0.0492 | 39 |
| 13 | drugs | 54569523500 | 0.0429 | 43 |
| 14 | conditions | 78552 | 0.0427 | 20 |
| 15 | conditions | 496 | 0.0327 | 27 |

## True survivors: top 15 codes by mean attention

| rank | type | code | mean attention | samples |
|---|---|---|---|---|
| 1 | drugs | 00409606211 | 0.2248 | 24 |
| 2 | drugs | 00067434504 | 0.1868 | 29 |
| 3 | conditions | 42820 | 0.1683 | 26 |
| 4 | conditions | 78551 | 0.1642 | 51 |
| 5 | procedures | 022 | 0.1525 | 31 |
| 6 | conditions | 5997 | 0.1512 | 51 |
| 7 | drugs | 00173069700 | 0.1406 | 27 |
| 8 | drugs | 00023050601 | 0.1295 | 134 |
| 9 | conditions | 2848 | 0.1203 | 21 |
| 10 | drugs | 00074131701 | 0.1180 | 44 |
| 11 | procedures | 9671 | 0.1136 | 620 |
| 12 | drugs | 00071036240 | 0.1111 | 26 |
| 13 | conditions | 87342 | 0.1031 | 34 |
| 14 | conditions | 41041 | 0.1006 | 43 |
| 15 | drugs | 00338005403 | 0.1003 | 24 |

## Confident errors

- False positive: true label 0, predicted probability 0.9462, 35 codes. Top attended: conditions:56981 (0.220), procedures:3891 (0.172), conditions:2762 (0.122), drugs:17478006235 (0.094), drugs:10019003783 (0.084)
- False positive: true label 0, predicted probability 0.9376, 8 codes. Top attended: drugs:00409606211 (0.512), conditions:5121 (0.161), conditions:2765 (0.137), drugs:00338004902 (0.090), procedures:9604 (0.045)
- False positive: true label 0, predicted probability 0.8236, 40 codes. Top attended: drugs:00703115303 (0.223), procedures:3891 (0.192), conditions:3481 (0.128), drugs:00338004904 (0.116), procedures:9672 (0.045)
- False negative: true label 1, predicted probability 0.0012, 6 codes. Top attended: conditions:3051 (0.240), conditions:2859 (0.169), drugs:00173044202 (0.166), procedures:458 (0.154), conditions:7904 (0.143)
- False negative: true label 1, predicted probability 0.0015, 22 codes. Top attended: procedures:4575 (0.074), conditions:60000 (0.067), conditions:2767 (0.067), procedures:5472 (0.066), conditions:25040 (0.064)
- False negative: true label 1, predicted probability 0.0016, 22 codes. Top attended: drugs:00071080540 (0.099), conditions:7861 (0.080), drugs:00338004904 (0.080), drugs:00173017755 (0.063), conditions:30560 (0.054)
