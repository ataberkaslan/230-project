# Experimental Results & Data Log

## Experiment Configuration (Partition 1)
- **Random Seed (`rng`):** `77316669`
- **Total Patients ($N$):** `297`
- **Training Set Size ($n$):** `200` (~67.3%)
- **Test Set Size ($n_{\text{test}}$):** `97` (~32.7%)

---

## Phase 2: Classifier Based on a Joint Conditional PMF

### Part 2.b — Class Prior Probabilities

| Class ($D$) | Meaning | Training Count ($n_d$) | Prior Probability $\widehat{P}(D = d) = n_d / n$ |
| :--- | :--- | :---: | :---: |
| **$D = 0$** | Absence of Heart Disease | $111$ | $111 / 200 = \mathbf{0.5550}$ |
| **$D = 1$** | Presence of Heart Disease | $89$ | $89 / 200 = \mathbf{0.4450}$ |
| **Total** | | **$200$** | **$1.0000$** |

---

### Part 2.c — Unsmoothed Conditional PMFs $P(X = x \mid D = d)$

Formula:
$$P(X = x \mid D = 0) = \frac{n_{x,0}}{111}, \qquad P(X = x \mid D = 1) = \frac{n_{x,1}}{89}$$

| State ($x$) | `sex` | `cp` | `fbs` | `exang` | $n_{x,0}$ | $P(X=x \mid D=0)$ | $n_{x,1}$ | $P(X=x \mid D=1)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0 | 1 | 0 | 0 | 2 | 0.0180 | 0 | 0.0000 |
| **2** | 0 | 1 | 0 | 1 | 0 | 0.0000 | 0 | 0.0000 |
| **3** | 0 | 1 | 1 | 0 | 1 | 0.0090 | 0 | 0.0000 |
| **4** | 0 | 1 | 1 | 1 | 0 | 0.0000 | 0 | 0.0000 |
| **5** | 0 | 2 | 0 | 0 | 9 | 0.0811 | 1 | 0.0112 |
| **6** | 0 | 2 | 0 | 1 | 1 | 0.0090 | 0 | 0.0000 |
| **7** | 0 | 2 | 1 | 0 | 0 | 0.0000 | 1 | 0.0112 |
| **8** | 0 | 2 | 1 | 1 | 1 | 0.0090 | 0 | 0.0000 |
| **9** | 0 | 3 | 0 | 0 | 19 | 0.1712 | 1 | 0.0112 |
| **10** | 0 | 3 | 0 | 1 | 2 | 0.0180 | 0 | 0.0000 |
| **11** | 0 | 3 | 1 | 0 | 1 | 0.0090 | 0 | 0.0000 |
| **12** | 0 | 3 | 1 | 1 | 0 | 0.0000 | 0 | 0.0000 |
| **13** | 0 | 4 | 0 | 0 | 7 | 0.0631 | 4 | 0.0449 |
| **14** | 0 | 4 | 0 | 1 | 4 | 0.0360 | 5 | 0.0562 |
| **15** | 0 | 4 | 1 | 0 | 0 | 0.0000 | 0 | 0.0000 |
| **16** | 0 | 4 | 1 | 1 | 0 | 0.0000 | 3 | 0.0337 |
| **17** | 1 | 1 | 0 | 0 | 5 | 0.0450 | 4 | 0.0449 |
| **18** | 1 | 1 | 0 | 1 | 2 | 0.0180 | 1 | 0.0112 |
| **19** | 1 | 1 | 1 | 0 | 3 | 0.0270 | 1 | 0.0112 |
| **20** | 1 | 1 | 1 | 1 | 0 | 0.0000 | 0 | 0.0000 |
| **21** | 1 | 2 | 0 | 0 | 12 | 0.1081 | 5 | 0.0562 |
| **22** | 1 | 2 | 0 | 1 | 0 | 0.0000 | 1 | 0.0112 |
| **23** | 1 | 2 | 1 | 0 | 2 | 0.0180 | 0 | 0.0000 |
| **24** | 1 | 2 | 1 | 1 | 0 | 0.0000 | 0 | 0.0000 |
| **25** | 1 | 3 | 0 | 0 | 14 | 0.1261 | 6 | 0.0674 |
| **26** | 1 | 3 | 0 | 1 | 2 | 0.0180 | 1 | 0.0112 |
| **27** | 1 | 3 | 1 | 0 | 7 | 0.0631 | 1 | 0.0112 |
| **28** | 1 | 3 | 1 | 1 | 1 | 0.0090 | 1 | 0.0112 |
| **29** | 1 | 4 | 0 | 0 | 9 | 0.0811 | 12 | 0.1348 |
| **30** | 1 | 4 | 0 | 1 | 6 | 0.0541 | 34 | 0.3820 |
| **31** | 1 | 4 | 1 | 0 | 1 | 0.0090 | 3 | 0.0337 |
| **32** | 1 | 4 | 1 | 1 | 0 | 0.0000 | 4 | 0.0449 |
| **Total** | | | | | **$111$** | **$1.0000$** | **$89$** | **$1.0000$** |

---

### Part 2.d — Laplace-Smoothed Conditional PMFs $\widehat{P}(X = x \mid D = d)$

Parameters: $\alpha = 1$, $S = 32$.
$$\widehat{P}(X = x \mid D = 0) = \frac{n_{x,0} + 1}{111 + 32} = \frac{n_{x,0} + 1}{143}, \qquad \widehat{P}(X = x \mid D = 1) = \frac{n_{x,1} + 1}{89 + 32} = \frac{n_{x,1} + 1}{121}$$

| State ($x$) | `sex` | `cp` | `fbs` | `exang` | $n_{x,0}$ | $\widehat{P}(X=x \mid D=0)$ | $n_{x,1}$ | $\widehat{P}(X=x \mid D=1)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0 | 1 | 0 | 0 | 2 | 0.0210 | 0 | 0.0083 |
| **2** | 0 | 1 | 0 | 1 | 0 | 0.0070 | 0 | 0.0083 |
| **3** | 0 | 1 | 1 | 0 | 1 | 0.0140 | 0 | 0.0083 |
| **4** | 0 | 1 | 1 | 1 | 0 | 0.0070 | 0 | 0.0083 |
| **5** | 0 | 2 | 0 | 0 | 9 | 0.0699 | 1 | 0.0165 |
| **6** | 0 | 2 | 0 | 1 | 1 | 0.0140 | 0 | 0.0083 |
| **7** | 0 | 2 | 1 | 0 | 0 | 0.0070 | 1 | 0.0165 |
| **8** | 0 | 2 | 1 | 1 | 1 | 0.0140 | 0 | 0.0083 |
| **9** | 0 | 3 | 0 | 0 | 19 | 0.1399 | 1 | 0.0165 |
| **10** | 0 | 3 | 0 | 1 | 2 | 0.0210 | 0 | 0.0083 |
| **11** | 0 | 3 | 1 | 0 | 1 | 0.0140 | 0 | 0.0083 |
| **12** | 0 | 3 | 1 | 1 | 0 | 0.0070 | 0 | 0.0083 |
| **13** | 0 | 4 | 0 | 0 | 7 | 0.0559 | 4 | 0.0413 |
| **14** | 0 | 4 | 0 | 1 | 4 | 0.0350 | 5 | 0.0496 |
| **15** | 0 | 4 | 1 | 0 | 0 | 0.0070 | 0 | 0.0083 |
| **16** | 0 | 4 | 1 | 1 | 0 | 0.0070 | 3 | 0.0331 |
| **17** | 1 | 1 | 0 | 0 | 5 | 0.0420 | 4 | 0.0413 |
| **18** | 1 | 1 | 0 | 1 | 2 | 0.0210 | 1 | 0.0165 |
| **19** | 1 | 1 | 1 | 0 | 3 | 0.0280 | 1 | 0.0165 |
| **20** | 1 | 1 | 1 | 1 | 0 | 0.0070 | 0 | 0.0083 |
| **21** | 1 | 2 | 0 | 0 | 12 | 0.0909 | 5 | 0.0496 |
| **22** | 1 | 2 | 0 | 1 | 0 | 0.0070 | 1 | 0.0165 |
| **23** | 1 | 2 | 1 | 0 | 2 | 0.0210 | 0 | 0.0083 |
| **24** | 1 | 2 | 1 | 1 | 0 | 0.0070 | 0 | 0.0083 |
| **25** | 1 | 3 | 0 | 0 | 14 | 0.1049 | 6 | 0.0579 |
| **26** | 1 | 3 | 0 | 1 | 2 | 0.0210 | 1 | 0.0165 |
| **27** | 1 | 3 | 1 | 0 | 7 | 0.0559 | 1 | 0.0165 |
| **28** | 1 | 3 | 1 | 1 | 1 | 0.0140 | 1 | 0.0165 |
| **29** | 1 | 4 | 0 | 0 | 9 | 0.0699 | 12 | 0.1074 |
| **30** | 1 | 4 | 0 | 1 | 6 | 0.0490 | 34 | 0.2893 |
| **31** | 1 | 4 | 1 | 0 | 1 | 0.0140 | 3 | 0.0331 |
| **32** | 1 | 4 | 1 | 1 | 0 | 0.0070 | 4 | 0.0413 |
| **Total** | | | | | **$111$** | **$1.0000$** | **$89$** | **$1.0000$** |

---

### Part 2.f — Joint Conditional PMF Classifier Evaluation (Test Set)

- **Test Set Accuracy:** $77 / 97 = \mathbf{0.7938}$ (**$79.38\%$**)

#### Confusion Matrix

| | Predicted $\widehat{D} = 0$ | Predicted $\widehat{D} = 1$ | Row Total (True) |
| :--- | :---: | :---: | :---: |
| **True $D = 0$ (No Disease)** | **$43$** ($\text{TN}$) | $6$ ($\text{FP}$) | $49$ |
| **True $D = 1$ (Disease)** | $14$ ($\text{FN}$) | **$34$** ($\text{TP}$) | $48$ |
| **Column Total (Predicted)** | $57$ | $40$ | **$97$** |



---

## Phase 3: Naive Bayes Classifier (Same 4 Features)

### Part 3.a — Class-Conditional PMFs (Laplace, $\alpha = 1$)

| Feature | Value | P(v\|D=0) | P(v\|D=1) |
|:--------|------:|----------:|----------:|
| sex | 0 | 0.4248 | 0.1758 |
| sex | 1 | 0.5752 | 0.8242 |
| **sex** | **Total** | **1.0000** | **1.0000** |
| cp | 1 | 0.1217 | 0.0753 |
| cp | 2 | 0.2261 | 0.0968 |
| cp | 3 | 0.4087 | 0.1183 |
| cp | 4 | 0.2435 | 0.7097 |
| **cp** | **Total** | **1.0000** | **1.0000** |
| fbs | 0 | 0.8407 | 0.8352 |
| fbs | 1 | 0.1593 | 0.1648 |
| **fbs** | **Total** | **1.0000** | **1.0000** |
| exang | 0 | 0.8230 | 0.4396 |
| exang | 1 | 0.1770 | 0.5604 |
| **exang** | **Total** | **1.0000** | **1.0000** |


### Part 3.c: Naive Bayes Classifier Results

**Test Accuracy:** 0.7835 (76 / 97) [78.35%]

#### Confusion Matrix (Rows: True D, Columns: Predicted D)

|  | Pred D=0 | Pred D=1 |
|:---|---:|---:|
| **True D=0** | 40 | 9 |
| **True D=1** | 12 | 36 |

**Different predictions (Joint vs NB):** 5

---

## Phase 4: Naive Bayes Classifier (All 13 Input Features)

### Part 4.a — Tertile Discretization

| Feature | t1 | t2 | Train Counts |
|:--------|---:|---:|:------------|
| age | 51.000 | 59.000 | 69, 69, 62 |
| trestbps | 124.167 | 140.000 | 67, 82, 51 |
| chol | 226.167 | 268.833 | 67, 66, 67 |
| thalach | 143.000 | 162.000 | 68, 72, 60 |
| oldpeak | 0.117 | 1.400 | 67, 71, 62 |


### Part 4.b: Class-Conditional PMFs (13 Features)

| Feature | Value | P(v\|D=0) | P(v\|D=1) |
|:--------|------:|----------:|----------:|
| age | 1 | 0.4386 | 0.2283 |
| age | 2 | 0.2982 | 0.4022 |
| age | 3 | 0.2632 | 0.3696 |
| **age** | **Total** | **1.0000** | **1.0000** |
| sex | 0 | 0.4248 | 0.1758 |
| sex | 1 | 0.5752 | 0.8242 |
| **sex** | **Total** | **1.0000** | **1.0000** |
| cp | 1 | 0.1217 | 0.0753 |
| cp | 2 | 0.2261 | 0.0968 |
| cp | 3 | 0.4087 | 0.1183 |
| cp | 4 | 0.2435 | 0.7097 |
| **cp** | **Total** | **1.0000** | **1.0000** |
| trestbps | 1 | 0.3772 | 0.2826 |
| trestbps | 2 | 0.3947 | 0.4239 |
| trestbps | 3 | 0.2281 | 0.2935 |
| **trestbps** | **Total** | **1.0000** | **1.0000** |
| chol | 1 | 0.4035 | 0.2500 |
| chol | 2 | 0.3421 | 0.3152 |
| chol | 3 | 0.2544 | 0.4348 |
| **chol** | **Total** | **1.0000** | **1.0000** |
| fbs | 0 | 0.8407 | 0.8352 |
| fbs | 1 | 0.1593 | 0.1648 |
| **fbs** | **Total** | **1.0000** | **1.0000** |
| restecg | 0 | 0.5702 | 0.4239 |
| restecg | 1 | 0.0175 | 0.0217 |
| restecg | 2 | 0.4123 | 0.5543 |
| **restecg** | **Total** | **1.0000** | **1.0000** |
| thalach | 1 | 0.1930 | 0.5217 |
| thalach | 2 | 0.3947 | 0.3152 |
| thalach | 3 | 0.4123 | 0.1630 |
| **thalach** | **Total** | **1.0000** | **1.0000** |
| exang | 0 | 0.8230 | 0.4396 |
| exang | 1 | 0.1770 | 0.5604 |
| **exang** | **Total** | **1.0000** | **1.0000** |
| oldpeak | 1 | 0.4298 | 0.2174 |
| oldpeak | 2 | 0.3772 | 0.3261 |
| oldpeak | 3 | 0.1930 | 0.4565 |
| **oldpeak** | **Total** | **1.0000** | **1.0000** |
| slope | 1 | 0.6140 | 0.2500 |
| slope | 2 | 0.3070 | 0.6522 |
| slope | 3 | 0.0789 | 0.0978 |
| **slope** | **Total** | **1.0000** | **1.0000** |
| ca | 0 | 0.7652 | 0.3441 |
| ca | 1 | 0.1478 | 0.3011 |
| ca | 2 | 0.0696 | 0.2258 |
| ca | 3 | 0.0174 | 0.1290 |
| **ca** | **Total** | **1.0000** | **1.0000** |
| thal | 3 | 0.7456 | 0.2717 |
| thal | 6 | 0.0614 | 0.1087 |
| thal | 7 | 0.1930 | 0.6196 |
| **thal** | **Total** | **1.0000** | **1.0000** |


### Part 4.c: Naive Bayes (13 Features) Results

**Test Accuracy:** 0.8660 (84 / 97) [86.60%]

#### Confusion Matrix (Rows: True D, Columns: Predicted D)

|  | Pred D=0 | Pred D=1 |
|:---|---:|---:|
| **True D=0** | 46 | 3 |
| **True D=1** | 10 | 38 |

#### Comparison

| Model | Test Accuracy |
|:---|---:|
| Joint PMF (4 features) | 79.38% |
| Naive Bayes (4 features) | 78.35% |
| Naive Bayes (13 features) | **86.60%** |

---

## Phase 5: Feature Selection and Logistic Regression

### Part 5.a — One-Hot Expansion

- **Training matrix:** 200 × 28
- **Test matrix:** 97 × 28

| Column | Feature |
|:---:|:---|
| X1 | age |
| X2 | sex_0 |
| X3 | sex_1 |
| X4 | cp_1 |
| X5 | cp_2 |
| X6 | cp_3 |
| X7 | cp_4 |
| X8 | trestbps |
| X9 | chol |
| X10 | fbs_0 |
| X11 | fbs_1 |
| X12 | restecg_0 |
| X13 | restecg_1 |
| X14 | restecg_2 |
| X15 | thalach |
| X16 | exang_0 |
| X17 | exang_1 |
| X18 | oldpeak |
| X19 | slope_1 |
| X20 | slope_2 |
| X21 | slope_3 |
| X22 | ca_0 |
| X23 | ca_1 |
| X24 | ca_2 |
| X25 | ca_3 |
| X26 | thal_3 |
| X27 | thal_6 |
| X28 | thal_7 |

---

### Part 5.b: Feature Ranking by |ρ|

| Rank | Col | Name | ρ |
|---:|:---:|:---|---:|
| 1 | X7 | cp_4 | +0.4857 |
| 2 | X26 | thal_3 | -0.4857 |
| 3 | X28 | thal_7 | +0.4494 |
| 4 | X22 | ca_0 | -0.4400 |
| 5 | X15 | thalach | -0.4252 |
| 6 | X17 | exang_1 | +0.4084 |
| 7 | X16 | exang_0 | -0.4084 |
| 8 | X19 | slope_1 | -0.3737 |
| 9 | X18 | oldpeak | +0.3725 |
| 10 | X20 | slope_2 | +0.3553 |
| 11 | X6 | cp_3 | -0.3343 |
| 12 | X3 | sex_1 | +0.2739 |
| 13 | X2 | sex_0 | -0.2739 |
| 14 | X25 | ca_3 | +0.2398 |
| 15 | X24 | ca_2 | +0.2351 |
| 16 | X23 | ca_1 | +0.1926 |
| 17 | X1 | age | +0.1885 |
| 18 | X5 | cp_2 | -0.1812 |
| 19 | X9 | chol | +0.1541 |
| 20 | X12 | restecg_0 | -0.1487 |
| 21 | X14 | restecg_2 | +0.1466 |
| 22 | X8 | trestbps | +0.1393 |
| 23 | X27 | thal_6 | +0.0888 |
| 24 | X4 | cp_1 | -0.0842 |
| 25 | X21 | slope_3 | +0.0326 |
| 26 | X13 | restecg_1 | +0.0111 |
| 27 | X11 | fbs_1 | +0.0057 |
| 28 | X10 | fbs_0 | -0.0057 |

#### Selected Features for Different K Values (`distinct = true`)

| K | Selected Features |
|---:|:---|
| 4 | cp_4, thal_3, ca_0, thalach |
| 6 | cp_4, thal_3, ca_0, thalach, exang_1, slope_1 |
| 8 | cp_4, thal_3, ca_0, thalach, exang_1, slope_1, oldpeak, sex_1 |
| 10 | cp_4, thal_3, ca_0, thalach, exang_1, slope_1, oldpeak, sex_1, age, chol |
| 13 | cp_4, thal_3, ca_0, thalach, exang_1, slope_1, oldpeak, sex_1, age, chol, restecg_0, trestbps, fbs_1 |


---

### Part 5.c & 5.d: Logistic Regression Results (Partition 1)

#### Summary Across $K$ (`distinct = true`)

| $K$ | Train Log-Likelihood $\ell(\mathbf{w}, b)$ | Test Accuracy | Correct / 97 | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | $-86.2027$ | **90.72%** | **88 / 97** | **47** | **2** | **7** | **41** |
| 6 | $-80.9697$ | 86.60% | 84 / 97 | 47 | 2 | 11 | 37 |
| 8 | $-76.8595$ | 89.69% | 87 / 97 | 46 | 3 | 7 | 41 |
| 10 | $-75.4711$ | 86.60% | 84 / 97 | 44 | 5 | 8 | 40 |
| 13 | $-71.9497$ | 88.66% | 86 / 97 | 46 | 3 | 8 | 40 |

- **Best $K$ (Partition 1):** $K = 4$ with **90.72%** test accuracy ($88 / 97$).

#### Fitted Parameters ($b$ and $\mathbf{w}$)

| Parameter | $K = 4$ | $K = 6$ | $K = 8$ | $K = 10$ | $K = 13$ |
|:---|---:|---:|---:|---:|---:|
| **Intercept $b$** | $+4.1442$ | $+2.4561$ | $+1.1341$ | $-0.6361$ | $-3.2232$ |
| `cp_4` | $+1.3133$ | $+1.2067$ | $+1.3000$ | $+1.3033$ | $+1.2738$ |
| `thal_3` | $-1.6339$ | $-1.4211$ | $-0.9063$ | $-0.8462$ | $-0.7872$ |
| `ca_0` | $-1.5918$ | $-1.8393$ | $-1.9500$ | $-1.8932$ | $-2.3089$ |
| `thalach` | $-0.0215$ | $-0.0076$ | $-0.0078$ | $-0.0091$ | $-0.0088$ |
| `exang_1` | — | $+0.6881$ | $+0.6668$ | $+0.6793$ | $+0.7861$ |
| `slope_1` | — | $-1.2200$ | $-1.0943$ | $-1.1488$ | $-1.3307$ |
| `oldpeak` | — | — | $+0.2585$ | $+0.2207$ | $+0.1625$ |
| `sex_1` | — | — | $+1.1644$ | $+1.4565$ | $+1.7691$ |
| `age` | — | — | — | $+0.0013$ | $-0.0153$ |
| `chol` | — | — | — | $+0.0067$ | $+0.0071$ |
| `restecg_0` | — | — | — | — | $-0.2580$ |
| `trestbps` | — | — | — | — | $+0.0280$ |
| `fbs_1` | — | — | — | — | $-0.9798$ |

#### Confusion Matrix for Best Model ($K = 4$)

| | Predicted $\widehat{D} = 0$ | Predicted $\widehat{D} = 1$ | Row Total (True) |
|:---|---:|---:|---:|
| **True $D = 0$** | **47** (TN) | 2 (FP) | 49 |
| **True $D = 1$** | 7 (FN) | **41** (TP) | 48 |
| **Column Total** | 54 | 43 | **97** |

---

### Part 5.e: Overall Classifier Comparison (Partition 1, Seed `77316669`)

| Classifier | Features Used | Test Accuracy | Correct / 97 | TN | FP | FN | TP |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Joint Conditional PMF (Phase 2) | 4 categorical (32 joint states) | 79.38% | 77 / 97 | 43 | 6 | 14 | 34 |
| Naive Bayes (Phase 3) | Same 4 categorical | 78.35% | 76 / 97 | 40 | 9 | 12 | 36 |
| Naive Bayes (Phase 4) | All 13 (5 tertile-binned + 8 cat.) | 86.60% | 84 / 97 | 46 | 3 | 10 | 38 |
| **Logistic Regression (Phase 5, $K=4$)** | **Top 4 (`cp_4`, `thal_3`, `ca_0`, `thalach`)** | **90.72%** | **88 / 97** | **47** | **2** | **7** | **41** |


---

## Alternative Random Partition (Partition 2 — Parts 2.g, 3.d, 4.d, 5.d)

### Experiment Configuration (Partition 2)
- **Random Seed (`rng`):** `33331111`
- **Total Patients ($N$):** `297`
- **Training Set Size ($n$):** `200` (~67.3%)
- **Test Set Size ($n_{\text{test}}$):** `97` (~32.7%)
- **Class Priors (Training Set):** $\widehat{P}(D = 0) = 107 / 200 = \mathbf{0.5350}$, $\widehat{P}(D = 1) = 93 / 200 = \mathbf{0.4650}$

---

### Part 2.g — Joint Conditional PMF Classifier (Partition 2)

- **Test Accuracy:** $72 / 97 = \mathbf{0.7423}$ (**$74.23\%$**)

| | Predicted $\widehat{D} = 0$ | Predicted $\widehat{D} = 1$ | Row Total (True) |
|:---|---:|---:|---:|
| **True $D = 0$** | **41** (TN) | 12 (FP) | 53 |
| **True $D = 1$** | 13 (FN) | **31** (TP) | 44 |
| **Column Total** | 54 | 43 | **97** |

---

### Part 3.d — Naive Bayes Classifier, 4 Features (Partition 2)

- **Test Accuracy:** $75 / 97 = \mathbf{0.7732}$ (**$77.32\%$**)
- **Different predictions (Joint vs. NB):** $7$

| | Predicted $\widehat{D} = 0$ | Predicted $\widehat{D} = 1$ | Row Total (True) |
|:---|---:|---:|---:|
| **True $D = 0$** | **41** (TN) | 12 (FP) | 53 |
| **True $D = 1$** | 10 (FN) | **34** (TP) | 44 |
| **Column Total** | 51 | 46 | **97** |

---

### Part 4.d — Naive Bayes Classifier, All 13 Features (Partition 2)

#### Tertile Discretization Thresholds (Partition 2 Training Set)

| Feature | $t_1$ | $t_2$ | Train Bin Counts |
|:---|---:|---:|:---|
| `age` | 51.000 | 59.000 | 74, 66, 60 |
| `trestbps` | 120.333 | 140.000 | 67, 86, 47 |
| `chol` | 219.167 | 256.833 | 67, 66, 67 |
| `thalach` | 143.000 | 161.000 | 70, 64, 66 |
| `oldpeak` | 0.000 | 1.200 | 71, 63, 66 |

- **Test Accuracy:** $80 / 97 = \mathbf{0.8247}$ (**$82.47\%$**)

| | Predicted $\widehat{D} = 0$ | Predicted $\widehat{D} = 1$ | Row Total (True) |
|:---|---:|---:|---:|
| **True $D = 0$** | **43** (TN) | 10 (FP) | 53 |
| **True $D = 1$** | 7 (FN) | **37** (TP) | 44 |
| **Column Total** | 50 | 47 | **97** |

---

### Part 5.d — Logistic Regression Across $K$ (Partition 2)

#### Selected Features (`distinct = true`, Partition 2)

| $K$ | Selected Features |
|---:|:---|
| 4 | `thal_3`, `cp_4`, `ca_0`, `slope_1` |
| 6 | `thal_3`, `cp_4`, `ca_0`, `slope_1`, `exang_1`, `thalach` |
| 8 | `thal_3`, `cp_4`, `ca_0`, `slope_1`, `exang_1`, `thalach`, `oldpeak`, `sex_1` |
| 10 | `thal_3`, `cp_4`, `ca_0`, `slope_1`, `exang_1`, `thalach`, `oldpeak`, `sex_1`, `age`, `restecg_0` |
| 13 | `thal_3`, `cp_4`, `ca_0`, `slope_1`, `exang_1`, `thalach`, `oldpeak`, `sex_1`, `age`, `restecg_0`, `trestbps`, `chol`, `fbs_0` |

#### Accuracy & Confusion Matrix Entries Across $K$ (Partition 2)

| $K$ | Train Log-Likelihood $\ell(\mathbf{w}, b)$ | Test Accuracy | Correct / 97 | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | $-70.5034$ | 84.54% | 82 / 97 | 44 | 9 | 6 | 38 |
| 6 | $-69.0970$ | 84.54% | 82 / 97 | 44 | 9 | 6 | 38 |
| 8 | $-64.7630$ | 84.54% | 82 / 97 | 45 | 8 | 7 | 37 |
| **10** | **$-64.7613$** | **85.57%** | **83 / 97** | **45** | **8** | **6** | **38** |
| 13 | $-59.1345$ | 83.51% | 81 / 97 | 44 | 9 | 7 | 37 |

- **Best $K$ (Partition 2):** $K = 10$ with **85.57%** test accuracy ($83 / 97$).

---

## Side-by-Side Comparison: Partition 1 vs. Partition 2

| Classifier / Setting | Partition 1 (`rng(77316669)`) | Partition 2 (`rng(33331111)`) | Difference (P2 − P1) |
|:---|---:|---:|---:|
| Phase 2 — Joint PMF (4 features) | 79.38% (77/97) | 74.23% (72/97) | $-5.15\%$ |
| Phase 3 — Naive Bayes (4 features) | 78.35% (76/97) | 77.32% (75/97) | $-1.03\%$ |
| Phase 4 — Naive Bayes (13 features) | 86.60% (84/97) | 82.47% (80/97) | $-4.12\%$ |
| Phase 5 — Logistic Regression ($K = 4$) | **90.72% (88/97)** | 84.54% (82/97) | $-6.19\%$ |
| Phase 5 — Logistic Regression ($K = 6$) | 86.60% (84/97) | 84.54% (82/97) | $-2.06\%$ |
| Phase 5 — Logistic Regression ($K = 8$) | 89.69% (87/97) | 84.54% (82/97) | $-5.15\%$ |
| Phase 5 — Logistic Regression ($K = 10$) | 86.60% (84/97) | **85.57% (83/97)** | $-1.03\%$ |
| Phase 5 — Logistic Regression ($K = 13$) | 88.66% (86/97) | 83.51% (81/97) | $-5.15\%$ |
