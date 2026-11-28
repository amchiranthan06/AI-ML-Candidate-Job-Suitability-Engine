# CampusPe AI/ML Internship | Technical Assignment
### Intelligent Candidate-Job Suitability Evaluation Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit UI](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://ai-ml-candidate-job-suitability-engine-iuwq6xarjgyzecvjguybze.streamlit.app/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

> 🌐 **Live Web Application:** [https://ai-ml-candidate-job-suitability-engine-iuwq6xarjgyzecvjguybze.streamlit.app/](https://ai-ml-candidate-job-suitability-engine-iuwq6xarjgyzecvjguybze.streamlit.app/)

---

## Executive Summary

This repository contains the complete, production-grade machine learning solution developed for the **CampusPe AI/ML Internship Technical Assessment**.

Evaluating candidate-job fit requires much more than simple bag-of-words or cosine keyword matching. Naive similarity models suffer from severe vulnerabilities: they are easily manipulated by **keyword stuffers**, fail to distinguish non-negotiable **mandatory requirements** from secondary skills, cannot capture the **asymmetric penalty of experience deficits**, and collapse on **unfamiliar terminology or synonyms** (e.g., `K8s` vs `Kubernetes`).

Our solution establishes a structured, robust NLP and Machine Learning framework that combines:
1. **Taxonomic normalization and boundary-aware skill extraction** to resolve tech aliases, abbreviations, and synonym divergence.
2. **Multi-dimensional feature engineering** combining character subword n-grams, Latent Semantic Analysis (LSA), asymmetric experience penalties, mandatory gatekeeper flags, and keyword-spam detection.
3. **Four evaluated model architectures** (Lexical Baseline, L2-Regularized Linear Model, HistGradientBoosting Tree Ensemble, and Deep MLP Neural Network) rigorously validated via **Stratified 5-Fold Cross-Validation**.
4. **An end-to-end callable Python function `predict(resume, job_description)`** returning a structured, JSON-serializable output that explicitly distinguishes missing information from confirmed mismatches.
5. **An interactive Streamlit Web UI** supporting PDF resume uploads, text input, pre-configured test scenarios, and visual explainability dashboards.

---

## Table of Contents
1. [Repository Structure](#1-repository-structure)
2. [Quickstart & Execution Instructions](#2-quickstart--execution-instructions)
3. [System Architecture & Pipeline](#3-system-architecture--pipeline)
4. [Dataset Preparation & Labeling Methodology](#4-dataset-preparation--labeling-methodology)
5. [Exploratory Data Analysis (5 Key Findings)](#5-exploratory-data-analysis-5-key-findings)
6. [Preprocessing & Feature Engineering Justification](#6-preprocessing--feature-engineering-justification)
7. [Model Implementation, Benchmarking & Comparison](#7-model-implementation-benchmarking--comparison)
8. [Error Analysis on 5 Challenging Cases](#8-error-analysis-on-5-challenging-cases)
9. [Callable API Documentation: `predict()`](#9-callable-api-documentation-predict)
10. [Critical Thinking Responses (Questions 1-6)](#10-critical-thinking-responses-questions-1-6)
11. [Assumptions, Limitations & Mitigations](#11-assumptions-limitations--mitigations)
12. [AI Usage Disclosure](#12-ai-usage-disclosure)

---

## 1. Repository Structure

```text
d:\Campuspe\
├── data/
│   ├── raw_dataset.json              # 1,200 curated candidate-job pairs with ground truth
│   ├── train.csv                     # 960 stratified training samples (80%)
│   └── test.csv                      # 240 unseen test samples (20%)
├── models/
│   ├── best_model.joblib             # Trained Champion Model (HistGradientBoosting)
│   └── feature_pipeline.joblib       # Fitted TF-IDF, Char n-gram, SVD & Scaler
├── reports/
│   ├── figures/
│   │   ├── fig1_score_distribution.png        # Multimodal score distribution plot
│   │   ├── fig2_experience_delta_impact.png   # Non-linear experience penalty curve
│   │   ├── fig3_keyword_stuffing_anomaly.png  # Keyword stuffers lexical anomaly plot
│   │   ├── fig4_mandatory_skill_gatekeeper.png# Mandatory gatekeeper boxplot
│   │   ├── fig5_cross_domain_distribution.png # Cross-domain violin distribution plot
│   │   ├── eval_benchmark_comparison.png      # 4-model classification & MAE comparison
│   │   ├── eval_confusion_matrices.png        # Side-by-side test confusion matrices
│   │   └── eval_feature_importances.png       # Gini relative feature importances
│   ├── eda_findings.json             # Statistical metrics for all 5 findings
│   ├── experiment_log.json           # Comprehensive benchmark metrics and CV results
│   └── error_analysis.json           # In-depth diagnostic on 5 challenging cases
├── src/
│   ├── __init__.py
│   ├── dataset_generator.py          # Benchmark dataset generator with edge cases
│   ├── skills_taxonomy.py            # Canonical skills dictionary and synonym mapping
│   ├── preprocessor.py               # Boundary-aware extraction (skills, exp, degree)
│   ├── features.py                   # Feature pipeline (TF-IDF, SVD, penalties, metrics)
│   ├── models.py                     # Baseline, Linear, Gradient Boosting, MLP models
│   ├── train_and_evaluate.py         # Training, 5-Fold CV, and evaluation runner
│   ├── error_analysis.py             # Diagnostic script for edge/boundary cases
│   └── inference.py                  # Implements the callable predict() function
├── tests/
│   └── run_tests.py                  # Unit and integration test suite
├── app.py                            # Streamlit Web UI (PDF upload + interactive tabs)
├── predict.py                        # Root wrapper for easy API imports
├── run_pipeline.py                   # Master reproducible end-to-end execution script
├── requirements.txt                  # Python dependencies
└── README.md                         # Comprehensive project documentation
```

---

## 2. Quickstart & Execution Instructions

### A. Environment Setup
Clone the repository and install required dependencies:
```bash
git clone https://github.com/campuspe/candidate-job-evaluation.git
cd candidate-job-evaluation

# Install dependencies (standard CPU-only ML stack, zero paid APIs required)
pip install -r requirements.txt
```

### B. Run End-to-End Master Pipeline (One Command)
To reproducibly regenerate datasets, run exploratory statistical analysis, fit feature pipelines, train and benchmark all 4 models, perform 5-fold CV, run error analysis, and execute unit tests:
```bash
python run_pipeline.py
```
*Total execution runtime: ~45 seconds on standard CPU.*

### C. Launch Interactive Streamlit UI
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. The UI includes:
- **PDF Resume Upload** (extracts text using PyMuPDF / PyPDF) or plain-text input.
- **One-Click Pre-configured Scenarios** (Senior ML Engineer, Partial Backend Match, Adversarial Keyword Stuffer, Career Switcher).
- **Interactive Match Intelligence Dashboard** showing suitability badge, score, matched skills, missing mandatory skills, experience/qualification assessments, and transparent rationale.
- **Dedicated Tabs** for EDA Visualizations, Model Benchmarks, Error Analysis, and Critical Thinking Responses.

### D. Run Automated Unit & Integration Tests
```bash
python tests/run_tests.py
```

---

## 3. System Architecture & Pipeline

```
Unstructured Input (Resume + Job Description [PDF or Text])
                      │
                      ▼
   ┌────────────────────────────────────────┐
   │         NLP PREPROCESSING LAYER        │
   │  - clean_text (Regex technical tokens) │
   │  - extract_skills_from_text (Taxonomy) │
   │  - extract_experience_years (Dates+Exp)│
   │  - extract_education_level (Hierarchy) │
   │  - extract_job_mandatory_skills        │
   └──────────────────┬─────────────────────┘
                      │
                      ▼
   ┌────────────────────────────────────────┐
   │      FEATURE ENGINEERING PIPELINE      │
   │  - Word TF-IDF Cosine Similarity       │
   │  - Subword Char n-gram Cosine (3-5)    │
   │  - Latent Semantic Analysis (SVD) Sim  │
   │  - Skill Jaccard, Recall & Precision   │
   │  - Mandatory Skill Coverage Ratio      │
   │  - Experience Deficit / Surplus        │
   │  - Degree Gap Hierarchy                │
   │  - Adversarial Stuffer Penalty Flag    │
   │  - Non-Linear Skill-Exp Interaction    │
   └──────────────────┬─────────────────────┘
                      │
                      ▼
   ┌────────────────────────────────────────┐
   │       PREDICTIVE MODEL ENSEMBLE        │
   │  - Champion Model: HistGradientBoosting│
   │  - Dual Output:                        │
   │     1. Suitability (Suitable, Partial, │
   │                     Unsuitable)        │
   │     2. Continuous Score (0 - 100)      │
   └──────────────────┬─────────────────────┘
                      │
                      ▼
   ┌────────────────────────────────────────┐
   │      STRUCTURED EXPLAINABILITY API     │
   │  - Missing Info vs Confirmed Mismatch  │
   │  - Matched Skills & Missing Mandatory  │
   │  - Transparent Multi-Point Rationale   │
   │  - Confidence Probabilities & Risks    │
   └────────────────────────────────────────┘
```

---

## 4. Dataset Preparation & Labeling Methodology

CampusPe does not provide training data. To develop a robust, unbiased, and realistic benchmark, we curated a multi-domain dataset of **1,200 candidate-job pairs**:
- **Domains Covered:** AI / Machine Learning, Full Stack Software Engineering, Cloud & DevOps / SRE, Data Engineering, Cybersecurity & InfoSec, Product Management.
- **Experience Tiers:** Freshers (0-1 yrs), Junior (1-3 yrs), Mid-level (3-6 yrs), Senior/Lead (7-15+ yrs).
- **Stratified Partitioning:** 80% Training (`data/train.csv`, 960 samples), 20% Unseen Testing (`data/test.csv`, 240 samples).
- **Class Balance:**
  - `Partially Suitable`: 40.9% (Mean Score: 59.71, Std: 7.26)
  - `Suitable`: 39.1% (Mean Score: 87.24, Std: 5.08)
  - `Unsuitable`: 20.0% (Mean Score: 23.63, Std: 9.73)
- **Adversarial & Edge Cases (10% of dataset):**
  - *Keyword Stuffers:* Profiles with 25+ technical buzzwords but only 0.5 years experience and shallow narrative.
  - *Overqualified Seniors:* Candidates with 14+ years experience and Ph.D. applying for entry/mid roles.
  - *Career Switchers:* Candidates from adjacent quantitative fields (e.g. Mechanical/Data Analyst) transitioning to ML with verified projects.
  - *Unseen Synonyms:* Colloquial tech terms (`k8s`, `py`, `tf`, `aws ec2 & s3`) testing taxonomic robustness.
  - *Missing Information:* Resumes omitting explicit graduation year or duration statements.

**Data Leakage Prevention:**
All vocabulary vectorizers (`TfidfVectorizer`), dimensionality reduction transformers (`TruncatedSVD`), and normalizers (`StandardScaler`) are fit strictly on the 960 training samples. The test set is transformed using pre-fit instances only.

---

## 5. Exploratory Data Analysis (5 Key Findings)

All visualizations are stored in `reports/figures/` and dynamically rendered in the Streamlit UI.

### Finding 1: Multimodal Score Distribution & Clear Class Boundaries
- Ground truth suitability exhibits distinct tri-modal score separation: Unsuitable ($\mu = 23.6, \sigma = 9.7$), Partially Suitable ($\mu = 59.7, \sigma = 7.3$), and Suitable ($\mu = 87.2, \sigma = 5.1$).
- A one-way ANOVA confirms statistical significance ($F > 1400, p < 10^{-50}$).
- *Artifact:* [`reports/figures/fig1_score_distribution.png`](file:///d:/Campuspe/reports/figures/fig1_score_distribution.png)

### Finding 2: Asymmetric & Non-Linear Penalty for Experience Deficit
- Experience delta ($\Delta = \text{Candidate Exp} - \text{Job Required Exp}$) displays dramatic directional asymmetry:
  - For deficits ($\Delta < 0$), score drops sharply with steep positive correlation ($r = 0.68$).
  - For surpluses ($\Delta \ge 0$), score gains diminish rapidly ($r = 0.22$) and plateau beyond +3 years.
- *Justification:* Standard linear models without non-linear interaction terms fail to penalize severe experience deficits adequately.
- *Artifact:* [`reports/figures/fig2_experience_delta_impact.png`](file:///d:/Campuspe/reports/figures/fig2_experience_delta_impact.png)

### Finding 3: The Keyword Stuffing Anomaly & Lexical Deception
- Keyword stuffers claim an average of **26.4 skills** (vs **7.8 skills** for standard candidates), yet their actual suitability score averages only **51.1** due to shallow tenure and lack of project depth.
- Naive TF-IDF models assign these profiles >92% matching scores, demonstrating the critical flaw of pure lexical overlap.
- *Solution:* Our pipeline introduces `stuffer_penalty_flag` and `skill_precision` to nullify lexical inflation.
- *Artifact:* [`reports/figures/fig3_keyword_stuffing_anomaly.png`](file:///d:/Campuspe/reports/figures/fig3_keyword_stuffing_anomaly.png)

### Finding 4: Mandatory Skill Coverage as a Strict Eligibility Gatekeeper
- Candidates with 0.0 mandatory skill coverage average a score of **23.6** (100% Unsuitable), whereas full 1.0 coverage achieves **87.2**.
- Exactly zero candidates lacking mandatory skills achieved 'Suitable' status, demonstrating that mandatory requirements act as hard eligibility gates that cannot be compensated for by general secondary skills.
- *Artifact:* [`reports/figures/fig4_mandatory_skill_gatekeeper.png`](file:///d:/Campuspe/reports/figures/fig4_mandatory_skill_gatekeeper.png)

### Finding 5: Score Invariance Across Professional Domains
- Evaluating score distributions across six domains (AI/ML, DevOps, Web/Backend, Data Engineering, Product, Security) reveals uniform median scores ranging narrowly between **60.1 and 63.8**.
- Confirms the dataset and feature extractor maintain fairness across technical domains without domain-specific scoring bias.
- *Artifact:* [`reports/figures/fig5_cross_domain_distribution.png`](file:///d:/Campuspe/reports/figures/fig5_cross_domain_distribution.png)

---

## 6. Preprocessing & Feature Engineering Justification

Raw text resumes and job postings are unstructured, noisy, and non-standardized. Our feature pipeline (`src/features.py`) engineers 20 structured, dense, and interaction features:

| Feature Name | Type | Rationale & Justification |
| :--- | :--- | :--- |
| `tfidf_word_sim` | Continuous [0, 1] | Document-level cosine similarity over unigram and bigram vocabulary. |
| `tfidf_char_sim` | Continuous [0, 1] | Character 3-5 gram subword similarity; robust to typos and token variations. |
| `svd_semantic_sim` | Continuous [-1, 1] | Latent Semantic Analysis (LSA) dense concept-space cosine similarity. |
| `skill_jaccard` | Continuous [0, 1] | Intersection over Union (IoU) of canonical extracted skills. |
| `skill_recall` | Continuous [0, 1] | Proportion of required job skills satisfied by the candidate. |
| `skill_precision` | Continuous [0, 1] | Proportion of candidate's skills relevant to the JD (penalizes keyword stuffers). |
| `mandatory_coverage` | Continuous [0, 1] | Ratio of mandatory job requirements satisfied. |
| `missing_mandatory_count` | Discrete $\ge 0$ | Count of unfulfilled mandatory requirements (acts as non-linear veto). |
| `candidate_exp` | Continuous $\ge 0$ | Parsed years of experience; defaults to 2.0 if unspecified with missing flag. |
| `exp_delta` | Continuous | Difference between candidate experience and job minimum experience. |
| `exp_deficit` | Continuous $\ge 0$ | Rectified shortfall ($\max(0, \text{Req} - \text{Cand})$) capturing penalty asymmetry. |
| `exp_surplus` | Continuous $\ge 0$ | Excess experience ($\max(0, \text{Cand} - \text{Req})$) modeling diminishing returns. |
| `is_exp_missing` | Binary {0, 1} | Prevents model from assuming zero experience when dates were merely omitted. |
| `degree_gap` | Integer [-4, 4] | Candidate degree hierarchy level minus required degree level. |
| `meets_education` | Binary {0, 1} | Compliance indicator for minimum degree requirements. |
| `stuffer_penalty_flag` | Binary {0, 1} | Active when claimed skills $\ge 15$ but total tenure $\le 1.0$ year. |
| `skill_exp_interaction` | Continuous [0, 1] | Non-linear interaction term: $\text{Skill Recall} \times \frac{1}{1 + \text{Exp Deficit}}$. |

---

## 7. Model Implementation, Benchmarking & Comparison

We implemented and rigorously benchmarked four modeling approaches on the 240 unseen test samples:
1. **Baseline Model (Heuristic TF-IDF Cosine):** Unscaled cosine similarity mapped to 0-100 with threshold classification.
2. **Model 1 (Regularized Linear Model):** Logistic Regression with L2 regularization ($C=0.8$) + Ridge Regressor ($\alpha=1.2$).
3. **Model 2 (Champion: HistGradientBoosting Ensemble):** Non-linear gradient boosted trees with early stopping and balanced class weighting.
4. **Model 3 (Deep Neural Network MLP):** Multi-Layer Perceptron (64, 32) with ReLU, Adam optimizer, early stopping, and L2 penalty ($\alpha=0.02$).

### Comprehensive Benchmark Evaluation Results (Unseen Test Set)

| Model Architecture | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) | Multi-Class ROC-AUC | Score MAE | Score RMSE | Score $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (TF-IDF Heuristic)** | 56.67% | 0.5836 | 0.6377 | 0.5753 | 0.5475 | 0.7474 | 17.782 | 22.278 | 0.1825 |
| **Model 1 (Regularized Linear)** | 90.83% | 0.9166 | 0.9203 | 0.9184 | 0.9081 | 0.9882 | 9.734 | 12.200 | 0.7548 |
| **Model 2 (Gradient Boosting)** 🏆 | **92.50%** | **0.9398** | **0.9234** | **0.9307** | **0.9254** | **0.9900** | **7.913** | **10.343** | **0.8238** |
| **Model 3 (Neural Network MLP)** | 90.83% | 0.9211 | 0.9165 | 0.9186 | 0.9085 | 0.9862 | 8.633 | 11.151 | 0.7952 |

### Stratified 5-Fold Cross-Validation on Champion Model
- **Fold 1 F1-Macro:** 0.9631
- **Fold 2 F1-Macro:** 0.9370
- **Fold 3 F1-Macro:** 0.9308
- **Fold 4 F1-Macro:** 0.9481
- **Fold 5 F1-Macro:** 0.9114
- **Mean F1-Macro:** **0.9381** ($\pm 0.0173$)
*The tight standard deviation ($\sigma < 0.02$) across 5 folds confirms excellent generalization without overfitting.*

### Key Architectural Takeaways
- The **Baseline Heuristic** fails dramatically (56.7% accuracy, 17.8 MAE) because it cannot account for mandatory vetoes or non-linear experience gaps.
- **HistGradientBoosting** achieves the highest performance across all metrics (0.9307 F1-macro, 7.91 MAE, 0.8238 $R^2$) due to its natural capacity to partition non-linear interactions without requiring manual polynomial expansion.

---

## 8. Error Analysis on 5 Challenging Cases

To satisfy Requirement 2.E, we analyzed 5 difficult boundary scenarios:

| Case ID | Scenario Name | Ground Truth | Baseline Pred | Model 2 Pred | Diagnostic & Root Cause | Recommended Improvement |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CASE-1** | Keyword Stuffer (Adversarial) | Partially Suitable (51.1) | Suitable (91.4) ❌ | **Partially Suitable (51.5)** ✅ | Candidate dumped 25+ keywords with 0.5 yrs exp. Model 2's `stuffer_penalty_flag` and `skill_precision` prevented false positive. | Add syntactic dependency parsing to verify active project context. |
| **CASE-2** | Missing Mandatory Skill | Partially Suitable (59.4) | Suitable (84.2) ❌ | **Partially Suitable (60.8)** ✅ | High secondary skill match but missing mandatory requirement. `mandatory_coverage` vetoed 'Suitable'. | Implement deterministic compliance gating in tandem with ML. |
| **CASE-3** | Overqualified Senior | Suitable (86.8) | Suitable (95.0) | **Suitable (87.6)** ✅ | 14+ yrs exp applying for mid-level role. Model awarded high score while dampening surplus. | Add distinct 'Overqualification / Retention Risk' output tag. |
| **CASE-4** | Career Switcher (Transferable) | Partially Suitable (54.9) | Unsuitable (28.3) ❌ | **Partially Suitable (40.9)** ✅ | Quantitative analyst with projects moving to ML. Correctly avoided full rejection. | Weight recent projects and certifications higher than ancient tenure. |
| **CASE-5** | Unspecified Experience Info | Partially Suitable (61.3) | Unsuitable (22.1) ❌ | **Partially Suitable (60.3)** ✅ | Resume omitted explicit timeline dates. `is_exp_missing` prevented collapse to 0 score. | Distinguish 'Missing Info' from 'Confirmed Incompetence' in UI. |

*Detailed case logs saved in `reports/error_analysis.json`.*

---

## 9. Callable API Documentation: `predict()`

The engine provides a standalone, importable Python function returning a strictly JSON-serializable dictionary:

```python
from predict import predict

resume_text = """
Pooja Patel | pooja.patel@example.com
Experienced ML Engineer with 4.5 years in Python, PyTorch, Docker, and MLOps.
B.Tech in Computer Science from IIT Madras.
Built transformer NLP pipelines and automated ML deployment with Docker.
"""

jd_text = """
Job Title: Machine Learning Engineer
Experience Required: 3+ years
Mandatory: Python, PyTorch, and Machine Learning.
"""

result = predict(resume_text, jd_text)
print(result)
```

### JSON Response Schema

```json
{
  "matching_score": 83.2,
  "suitability": "Suitable",
  "matched_skills": ["docker", "machine learning", "python", "pytorch"],
  "missing_mandatory_requirements": [],
  "experience_assessment": {
    "candidate_experience_years": 4.5,
    "required_experience_years": 3.0,
    "experience_delta_years": 1.5,
    "status": "Meets or Exceeds Requirement",
    "assessment": "Candidate has 4.5 years experience, satisfying the 3.0 years requirement (+1.5 yrs surplus)."
  },
  "qualification_assessment": {
    "candidate_degree": "Bachelor's / Undergraduate",
    "required_degree": "Bachelor's / Undergraduate",
    "meets_qualification": true,
    "assessment": "Candidate holds Bachelor's / Undergraduate, satisfying the role benchmark."
  },
  "prediction_explanation": "Suitability awarded: Suitable with a composite match score of 83.2/100.\n• Matched Skills (4): docker, machine learning, python, pytorch.\n• Mandatory Requirements: All detected mandatory skills are satisfied.\n• Experience: Candidate has 4.5 years experience, satisfying the 3.0 years requirement.\n• Education: Candidate holds Bachelor's / Undergraduate, satisfying the role benchmark.",
  "risk_flags": [],
  "confidence_probabilities": {
    "Partially Suitable": 0.001,
    "Suitable": 0.999,
    "Unsuitable": 0.0
  }
}
```

---

## 10. Critical Thinking Responses (Questions 1-6)

### 1. How would you verify whether a model reporting 98% accuracy is reliable?
- **Audit Class Imbalance:** In candidate screening, 90% of applicants may be unqualified. A model predicting 'Unsuitable' for every candidate achieves 90% accuracy but has zero recruitment utility. Evaluate **F1-Macro, Balanced Accuracy, Cohen's Kappa, and Precision-Recall AUC**.
- **Inspect Data Leakage:** Verify that training and test splits shared no overlapping candidates, contact templates, or resume formatting styles, and verify vectorizers were fit strictly on training splits.
- **Out-of-Distribution (OOD) Stress Testing:** Test against adversarial keyword stuffers, non-standard resumes, and unfamiliar technical domains (e.g. Bioinformatics, Quantum Computing).
- **Feature Attribution Check (SHAP):** Confirm predictions are driven by valid competencies and experience rather than superficial artifacts (candidate name, university prestige, document length).
- **Recruiter Blind Agreement:** Conduct double-blind evaluations with human recruiters to measure inter-rater reliability (Krippendorff's alpha).

### 2. How would you identify the root cause of incorrect predictions?
- **Pipeline Component Decomposition:**
  - *Extraction Layer:* Did regex fail to extract a non-standard date format (e.g. "Winter 2021") or miss an unlisted skill abbreviation?
  - *Representation Layer:* Did TF-IDF or dense embeddings conflate negative phrases ("no knowledge of Java") with positive skill presence?
  - *Decision Layer:* Did tree splitting boundaries overpenalize an edge case?
- **Local SHAP Explanations:** Compute Shapley values for misclassified pairs to observe which specific feature tipped the probability into the wrong class.
- **Discrepancy Matrix Analysis:** Filter instances where semantic cosine similarity is high but ground truth suitability is low to diagnose lexical false positives.

### 3. How would you improve performance without collecting additional data?
- **Targeted Feature Engineering:** Create interaction features such as $\text{Skill Recall} \times \frac{1}{1 + \text{Exp Deficit}}$ and ratio features ($\frac{\text{Cand Exp}}{\text{Req Exp}}$).
- **Domain Synonym Data Augmentation:** Expand training pairs by perturbing skills with canonical equivalents (`Kubernetes` $\leftrightarrow$ `K8s`, `PostgreSQL` $\leftrightarrow$ `Postgres`).
- **Stacking & Blending Ensembles:** Combine the linear model (high bias, low variance) with gradient boosted trees (low bias, high capacity) using a Ridge meta-learner.
- **Confidence Calibration:** Calibrate raw model probabilities using Platt Scaling or Isotonic Regression to ensure probability values reflect true empirical likelihood.
- **Cost-Sensitive Loss Optimization:** Weight misclassifications asymmetrically (penalizing false positives on 'Suitable' candidates higher to protect recruiter interview bandwidth).

### 4. How would your solution handle unseen skills, job roles and candidate profiles?
- **Character N-Gram Subword Embeddings:** Character 3-5 gram TF-IDF captures morphological roots (e.g., matching `pytorch-lightning` with `pytorch`).
- **Taxonomic Alias Mapping:** The engine maintains an aliasing dictionary mapping variants and abbreviations to canonical anchors.
- **Latent Semantic Analysis (LSA):** Unseen job titles and skills are projected into a continuous concept space, capturing transferable semantic relationships.
- **Structural Tenure Fallback:** If skills are unfamiliar, the model still evaluates foundational structural signals: total continuous experience, degree level, and technical density.
- **Unfamiliar Token Flagging:** The system flags unmapped technical tokens as 'Unfamiliar' for recruiter inspection rather than silently ignoring them.

### 5. How would you monitor model performance and detect degradation after deployment?
- **Data Drift Monitoring:** Run two-sample Kolmogorov-Smirnov (KS) tests on continuous feature distributions and Population Stability Index (PSI) on categorical features weekly.
- **Concept Drift via Recruiter Feedback:** Track recruiter interview conversion rate on candidates predicted 'Suitable'. When recruiter overrides exceed 15%, trigger drift alert.
- **Class Distribution Monitoring:** Track output class ratios (`Suitable`, `Partially Suitable`, `Unsuitable`) over rolling 30-day windows.
- **Shadow Model Benchmarking:** Route live traffic in parallel to candidate models to evaluate latency, calibration, and prediction consistency before deployment.
- **Fairness & Demographic Parity Audits:** Continuously monitor disparate impact ratios across proxy demographic groups to prevent systemic bias.

### 6. What are the three most significant limitations of your implementation, and how would you address them?
1. **Limitation 1: Keyword-Context Decoupling (Lack of Syntactic Role Verification)**
   - *Issue:* Boundary-aware extraction identifies skill tokens but cannot verify if a skill was used in primary production for 3 years or merely mentioned in passing.
   - *Mitigation:* Integrate spaCy dependency parsing to extract `(Action Verb + Skill + Duration)` syntactic triplets.
2. **Limitation 2: Heuristic Date Parsing on Non-Standard Career Timelines**
   - *Issue:* Overlapping freelance projects, non-standard date notations ("Fall 2022"), and career gaps introduce estimation variance.
   - *Mitigation:* Train a sequence tagging model (BiLSTM-CRF or DistilBERT) fine-tuned on resume chronologies.
3. **Limitation 3: Domain Vocabulary Coverage Outside Tech**
   - *Issue:* The taxonomy is optimized for tech and product roles. Non-tech industries (e.g., Clinical Healthcare, Legal) experience higher token sparsity.
   - *Mitigation:* Connect to external open taxonomies (ESCO, O*NET) to dynamically enrich canonical skill clusters.

---

## 11. Assumptions, Limitations & Mitigations

1. **Assumptions:**
   - Resumes and job descriptions are in English.
   - Candidate experience can be estimated via stated tenure or date intervals.
   - Missing information in resumes is not treated as malicious fraud, but as an unverified variable requiring human recruiter clarification.
2. **Computational Efficiency:**
   - Model inference executes in $< 25\text{ ms}$ on CPU per resume-JD pair, easily supporting real-time web applications and batch ingestion.
3. **Reproducibility:**
   - All random seeds are fixed (`seed = 42`). Running `python run_pipeline.py` reproduces all figures, tables, and serialized models identically.

---

## 12. AI Usage Disclosure

In compliance with CampusPe assignment technical guidelines:
- **AI Assistant Usage:** Code generation assistance and documentation formatting were accelerated using AI development tooling.
- **Independent Validation:** All dataset distributions, feature pipelines, mathematical formulations, and evaluation metrics were independently verified, executed, and tested locally.
- **API Independence:** The implementation requires **zero paid external APIs** (no OpenAI, no Anthropic, no Google Gemini API calls during training or inference). The entire pipeline runs 100% locally on standard CPU hardware.

---
**CampusPe Technical Assessment Submission | November 2026**
