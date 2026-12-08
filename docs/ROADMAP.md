# Roadmap

All work from setup to submission, in order. Rules and grading are in `REQUIREMENTS.md`; the reasoning behind the method is in `PROJECTPLAN.md`.

Items in the same phase can be done in parallel. The **critical path** (the items that set the finish date) is:

**M1 → M2 → M3 → M5 → E1 → E2 → R3 → R4 → F1**

Anything that speeds up the model build speeds up the whole project. Do everything else early.

---

## Phase 0: Setup (done)

- [x] **S1** Environment installed, official data in `data/`, `--verify` passes, cohort numbers match.
- [x] **S2** RNN baseline on both tasks, seeds 42/43/44 → `output/result_*_rnn_seed*.json`.

## Phase 1: Foundations (all in parallel, start now)

- [ ] **M1** Choose the method and name 2–3 removable components for ablations. *(critical)*
- [ ] **I1** Move hyperparameters into `configs/*.yaml` and add a `--config` flag. Add a baseline config.
- [ ] **I2** Aggregation script: read `output/result_*.json`, print Table 1 (with Δ) and Table 2 as mean ± std, in Markdown and LaTeX. Test on the baseline results.
- [ ] **I3** Fix `.gitignore` so final checkpoints are kept; keep `data/` ignored; re-export `environment.yml`.
- [ ] **E0** *(optional)* Run built-in `--model retain` and `--model transformer`, both tasks × 3 seeds.
- [ ] **R1** Report skeleton on Overleaf: intro, related work, task and cohort, dataset stats, baseline, data statement, draft limitations.

## Phase 2: Build the method

- [ ] **M2** Model class: PyHealth `BaseModel` subclass, same constructor as RNN, `forward()` returns `{loss, y_prob, y_true}`, registered in `MODELS`. *(needs M1)*
- [ ] **M3** Full model trains on `--dev`, then on full data for one seed, and matches or beats RNN on validation. *(needs M2, I1; critical)*
- [ ] **M4** One config flag and one config file per ablation (e.g. `use_self_attn`, `use_type_emb`, `use_class_weight`). *(needs M3)*
- [ ] **M5** Small hyperparameter grid on the **validation** split only; freeze the final config. *(needs M3; critical)*
- [ ] **R2** Method section: architecture figure, component definitions, design reasons. *(needs M3)*

## Phase 3: Experiments

- [ ] **E1** Final runs: method on both tasks × 3 seeds, each mortality ablation × 3 seeds. Save logs and checkpoints. *(needs M4, M5; critical)*
- [ ] **I4** `run_all` script: baseline + method + ablations × tasks × seeds, then aggregation. *(needs I1, M4)*
- [ ] **E2** Build Tables 1 and 2 with the I2 script. *(needs E1, I2; critical)*
- [ ] **E3** Cost table: parameters, train time, inference time, peak memory, hardware, baseline vs. method. *(needs E1)*
- [ ] **X1** *(extra credit)* Robustness: drop 10/30/50% of codes (or a whole code type) at test time, plot RNN vs. method. *(needs E1 checkpoints)*
- [ ] **X2** *(extra credit)* Interpretability: top-attended codes for deaths vs. survivors, plus 2–3 error case studies. *(needs E1 checkpoints)*

## Phase 4: Write-up and delivery

- [ ] **R3** Results and analysis: Table 1, Table 2, cost, X1/X2 figures, honest prolonged-stay analysis. *(needs E2, E3; critical)*
- [ ] **I5** README plus clean-room check: someone reproduces all numbers from a fresh clone and environment. *(needs I3, I4)*
- [ ] **R4** Final report: 6–10 pages, proofread, every claim cites a table or figure. *(needs R1, R2, R3; critical)*
- [ ] **P1** Slides (8–10 min): Motivation → Method → Results → Takeaways, one section per member. *(needs E2, R3 draft)*
- [ ] **P2** Timed rehearsal with all four members. *(needs P1)*
- [ ] **F1** Submit: tag the repo commit, report PDF, slides. *(needs R4, I5, P2)*
