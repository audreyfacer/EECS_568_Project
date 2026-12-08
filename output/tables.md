
### Table 1

| Model | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
|---|---|---|---|---|
| RNN | 0.865 ± 0.008 (n=3) | 0.414 ± 0.013 (n=3) | 0.598 ± 0.007 (n=3) | 0.289 ± 0.005 (n=3) |
| Method | 0.866 ± 0.007 (n=3) | 0.401 ± 0.015 (n=3) | 0.593 ± 0.003 (n=3) | 0.280 ± 0.003 (n=3) |
| Δ (Method - RNN) | +0.001 | -0.013 | -0.006 | -0.008 |

% Table 1
\begin{tabular}{lcccc}
\hline
Model & Mortality AUROC & Mortality AUPRC & LOS AUROC & LOS AUPRC \\
\hline
RNN & 0.865 $\pm$ 0.008 (n=3) & 0.414 $\pm$ 0.013 (n=3) & 0.598 $\pm$ 0.007 (n=3) & 0.289 $\pm$ 0.005 (n=3) \\
Method & 0.866 $\pm$ 0.007 (n=3) & 0.401 $\pm$ 0.015 (n=3) & 0.593 $\pm$ 0.003 (n=3) & 0.280 $\pm$ 0.003 (n=3) \\
$\Delta$ (Method - RNN) & +0.001 & -0.013 & -0.006 & -0.008 \\
\hline
\end{tabular}

### Table 2 (mortality ablations)

| Variant | AUROC | AUPRC |
|---|---|---|
| codeattn | 0.866 ± 0.007 (n=3) | 0.401 ± 0.015 (n=3) |
| codeattn_no_selfattn | 0.837 ± 0.023 (n=3) | 0.271 ± 0.012 (n=3) |
| codeattn_no_attnpool | 0.857 ± 0.010 (n=3) | 0.388 ± 0.002 (n=3) |
| codeattn_classweight | 0.855 ± 0.011 (n=3) | 0.338 ± 0.048 (n=3) |

% Table 2 (mortality ablations)
\begin{tabular}{lcc}
\hline
Variant & AUROC & AUPRC \\
\hline
codeattn & 0.866 $\pm$ 0.007 (n=3) & 0.401 $\pm$ 0.015 (n=3) \\
codeattn\_no\_selfattn & 0.837 $\pm$ 0.023 (n=3) & 0.271 $\pm$ 0.012 (n=3) \\
codeattn\_no\_attnpool & 0.857 $\pm$ 0.010 (n=3) & 0.388 $\pm$ 0.002 (n=3) \\
codeattn\_classweight & 0.855 $\pm$ 0.011 (n=3) & 0.338 $\pm$ 0.048 (n=3) \\
\hline
\end{tabular}

### Cost

| Task | Model | Params | Param MB | Train s | Infer s | CPU |
|---|---|---|---|---|---|---|
| los | codeattn | 759618 | 2.90 | 154.3 | 1.66 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| los | rnn | 1716609 | 6.55 | 149.7 | 0.72 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | codeattn | 759618 | 2.90 | 155.0 | 1.65 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | codeattn_classweight | 759618 | 2.90 | 155.3 | 1.72 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | codeattn_no_attnpool | 759553 | 2.90 | 152.7 | 1.65 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | codeattn_no_selfattn | 709634 | 2.71 | 38.3 | 0.54 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| mortality | rnn | 1716609 | 6.55 | 162.7 | 0.78 | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |

% Cost
\begin{tabular}{lcccccc}
\hline
Task & Model & Params & Param MB & Train s & Infer s & CPU \\
\hline
los & codeattn & 759618 & 2.90 & 154.3 & 1.66 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
los & rnn & 1716609 & 6.55 & 149.7 & 0.72 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & codeattn & 759618 & 2.90 & 155.0 & 1.65 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & codeattn\_classweight & 759618 & 2.90 & 155.3 & 1.72 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & codeattn\_no\_attnpool & 759553 & 2.90 & 152.7 & 1.65 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & codeattn\_no\_selfattn & 709634 & 2.71 & 38.3 & 0.54 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
mortality & rnn & 1716609 & 6.55 & 162.7 & 0.78 & Intel64 Family 6 Model 154 Stepping 4, GenuineIntel \\
\hline
\end{tabular}
