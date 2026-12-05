# EE230 Mini-Project: Probabilistic Classification of Heart Disease

## Files
- `heart_disease_probability_project.pdf` — Project instructions and report guidelines.
- `cleveland_heart_data.txt` — Dataset ($297 \times 14$). Cols 1–13 are features; Col 14 is target ($0 \to D=0$, $1\text{--}4 \to D=1$).
- `main.m` — Main MATLAB script that runs the classifiers and prints results.
- `data.md` — Formatted tables and outputs from `main.m` ready to use when writing the report.

## How `main.m` Works
- **Reproducibility:** Runs two fixed seeds — **Partition 1** (`rng(77316669)`) with full detailed tables and **Partition 2** (`rng(33331111)`) for partition-sensitivity experiments (Parts 2.g, 3.d, 4.d, 5.d), each using a randomized $200 / 97$ train/test split.
- **Output Toggle:** Set `output_on = true` (or `false`) at the top of `main.m` to enable/mute `printf` console output.
- **State Encoding (Part 2):** `get_state` maps the 4 categorical features (`sex`, `cp`, `fbs`, `exang`) into a unique 5-bit state index $x \in \{1, \dots, 32\}$.

## Progress Checklist
- [x] **Part 1 & 2.a:** Data loading, binary target conversion, random train/test split
- [x] **Part 2.b–2.f:** Joint conditional PMF classifier, Laplace smoothing ($\alpha=1$), test accuracy ($79.38\%$) & confusion matrix (logged in `data.md`)
- [x] **Part 3:** Naive Bayes classifier (same 4 features)
- [x] **Part 4:** Naive Bayes classifier (all 13 features with tertile discretization)
- [x] **Part 5:** One-hot encoding, correlation feature selection (top $K$), and logistic regression (`glmfit` / `glmval`)
- [x] **Parts 2.g, 3.d, 4.d, 5.d:** Repeat experiments with a second random seed/partition (`rng(33331111)`) & side-by-side comparison
