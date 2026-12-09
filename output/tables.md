
### Table 1

| Model | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
|---|---|---|---|---|
| RNN | 0.865 ± 0.008 (n=3) | 0.414 ± 0.013 (n=3) | 0.598 ± 0.007 (n=3) | 0.289 ± 0.005 (n=3) |
| RNN + weight decay | 0.875 ± 0.003 (n=3) | 0.445 ± 0.017 (n=3) | 0.608 ± 0.003 (n=3) | 0.299 ± 0.002 (n=3) |
| FM | 0.876 ± 0.002 (n=3) | 0.483 ± 0.012 (n=3) | 0.618 ± 0.002 (n=3) | 0.306 ± 0.002 (n=3) |
| Δ (FM - RNN) | +0.011 | +0.069 | +0.019 | +0.018 |
| Δ (FM - RNN + weight decay) | +0.001 | +0.039 | +0.009 | +0.008 |

% Table 1
\begin{tabular}{lcccc}
\hline
Model & Mortality AUROC & Mortality AUPRC & LOS AUROC & LOS AUPRC \\
\hline
RNN & 0.865 $\pm$ 0.008 (n=3) & 0.414 $\pm$ 0.013 (n=3) & 0.598 $\pm$ 0.007 (n=3) & 0.289 $\pm$ 0.005 (n=3) \\
RNN + weight decay & 0.875 $\pm$ 0.003 (n=3) & 0.445 $\pm$ 0.017 (n=3) & 0.608 $\pm$ 0.003 (n=3) & 0.299 $\pm$ 0.002 (n=3) \\
FM & 0.876 $\pm$ 0.002 (n=3) & 0.483 $\pm$ 0.012 (n=3) & 0.618 $\pm$ 0.002 (n=3) & 0.306 $\pm$ 0.002 (n=3) \\
$\Delta$ (FM - RNN) & +0.011 & +0.069 & +0.019 & +0.018 \\
$\Delta$ (FM - RNN + weight decay) & +0.001 & +0.039 & +0.009 & +0.008 \\
\hline
\end{tabular}

### Table 2 (mortality ablations)

| Variant | AUROC | AUPRC |
|---|---|---|
| fm | 0.876 ± 0.002 (n=3) | 0.483 ± 0.012 (n=3) |
| fm_no_interactions | 0.870 ± 0.002 (n=3) | 0.464 ± 0.010 (n=3) |
| fm_no_counts | 0.877 ± 0.003 (n=3) | 0.479 ± 0.008 (n=3) |

% Table 2 (mortality ablations)
\begin{tabular}{lcc}
\hline
Variant & AUROC & AUPRC \\
\hline
fm & 0.876 $\pm$ 0.002 (n=3) & 0.483 $\pm$ 0.012 (n=3) \\
fm\_no\_interactions & 0.870 $\pm$ 0.002 (n=3) & 0.464 $\pm$ 0.010 (n=3) \\
fm\_no\_counts & 0.877 $\pm$ 0.003 (n=3) & 0.479 $\pm$ 0.008 (n=3) \\
\hline
\end{tabular}

### Cost

| Task | Model | Params | Param MB | Train s | Infer s | CPU |
|---|---|---|---|---|---|---|
| los | fm | 726209 | 2.77 | 82.0 | 0.66 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| los | rnn | 1716609 | 6.55 | 264.3 | 1.08 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| los | rnn_wd | 1716609 | 6.55 | 509.3 | 3.84 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | fm | 726209 | 2.77 | 82.3 | 0.63 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | fm_no_counts | 726017 | 2.77 | 83.7 | 0.68 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | fm_no_interactions | 722113 | 2.75 | 76.3 | 0.63 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | rnn | 1716609 | 6.55 | 229.7 | 0.97 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | rnn_wd | 1716609 | 6.55 | 663.7 | 5.09 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |

% Cost
\begin{tabular}{lcccccc}
\hline
Task & Model & Params & Param MB & Train s & Infer s & CPU \\
\hline
los & fm & 726209 & 2.77 & 82.0 & 0.66 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
los & rnn & 1716609 & 6.55 & 264.3 & 1.08 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
los & rnn\_wd & 1716609 & 6.55 & 509.3 & 3.84 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & fm & 726209 & 2.77 & 82.3 & 0.63 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & fm\_no\_counts & 726017 & 2.77 & 83.7 & 0.68 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & fm\_no\_interactions & 722113 & 2.75 & 76.3 & 0.63 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & rnn & 1716609 & 6.55 & 229.7 & 0.97 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & rnn\_wd & 1716609 & 6.55 & 663.7 & 5.09 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
\hline
\end{tabular}
