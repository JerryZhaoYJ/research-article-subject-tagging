# Research Article Subject Tagging

A non-deep-learning NLP pipeline for automatically tagging research articles with one of five subject labels for a university search system.

This project is framed as an **offline batch classification** problem: the university can tag new articles overnight, but users strongly prefer **not** to be shown irrelevant results at search time. That makes **macro precision** the primary model-selection metric.

## Project overview

We predict an article's `subject` from its `title` and `abstract`, compare multiple text representations and traditional machine learning models, and then inspect model errors to understand where the classifier struggles.

**Input**
- `title`
- `abstract`

**Target**
- `subject`

**Labels**
- `phys_sci`
- `engi_tech`
- `healh_sci`
- `life_sci`
- `soc_sci`

> Note: the label `healh_sci` is reproduced exactly as it appears in the provided dataset.

## Dataset

- **38,686** articles after cleaning
- **5** subject labels
- **0** missing values in `title`, `abstract`, or `subject`
- Clear but manageable class imbalance:
  - `phys_sci`: 13,048
  - `engi_tech`: 9,211
  - `healh_sci`: 7,633
  - `life_sci`: 5,651
  - `soc_sci`: 3,143

The largest class is about **4.15x** the smallest class, so class balance should be made explicit when interpreting aggregate metrics.

![Class distribution](assets/class_distribution.png)

## Experimental design

To keep the workflow leakage-safe, the train / validation / test split is created **before** fitting any vectorizer. TF-IDF is fit on the training data only, then applied to validation and test data.

### Split sizes

- Train: **24,758**
- Validation: **6,190**
- Test: **7,738**

### Text representations compared

Using the same Logistic Regression baseline on the validation set:

| Text field | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Title + abstract | 0.7283 | **0.7294** | 0.6983 | 0.7105 |
| Abstract only | 0.7223 | 0.7212 | 0.6909 | 0.7024 |
| Title only | 0.6472 | 0.6517 | 0.5882 | 0.6075 |

`title + abstract` was selected for the final comparison.

![Validation macro precision by text field](assets/field_comparison_macro_precision.png)

## Models compared

Three non-deep-learning models were evaluated on the validation set:

1. **Multinomial Naive Bayes + CountVectorizer**
2. **Logistic Regression + TF-IDF**
3. **Linear SVM + TF-IDF**

These were chosen to give a strong progression from a simple bag-of-words baseline to two standard linear models that usually work well on sparse text features.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Fit Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM + TF-IDF | **0.7414** | **0.7369** | **0.7218** | **0.7280** | 19.6868 | 1.7239 |
| Logistic Regression + TF-IDF | 0.7283 | 0.7294 | 0.6983 | 0.7105 | 46.4679 | 1.7667 |
| MultinomialNB + CountVectorizer | 0.7013 | 0.6781 | 0.7166 | 0.6886 | 17.5049 | 1.6763 |

![Validation macro precision by model](assets/model_comparison_macro_precision.png)

## Final model

**Selected model:** `Linear SVM + TF-IDF` using **title + abstract**

After model selection, the final Linear SVM was retrained on **train + validation** and evaluated once on the held-out test set.

### Held-out test results

- **Accuracy:** 0.7467
- **Macro Precision:** **0.7483**
- **Macro Recall:** 0.7320
- **Macro F1:** 0.7394
- **Weighted F1:** 0.7460
- **Fit time:** 24.6303 seconds
- **Predict time:** 2.1530 seconds

This combination gave the best balance between search quality and the assignment's operational constraint that tagging can happen overnight.

## Why macro precision matters most

The downstream use case is search. If an article is tagged with the wrong subject, it can appear in irrelevant search results. In this setting, **false positives are more costly than slow batch inference**, so **macro precision** is the main metric used for model selection.

Macro averaging is also important because it prevents the largest subject areas from dominating the evaluation.

## Error analysis

The error analysis goes beyond a top-line metric and looks at where the model fails.

### Hardest class

The hardest subject was **`life_sci`**:

- Precision: 0.6625
- Recall: 0.6133
- F1: 0.6369

### Most common confusion pairs

| True label | Predicted label | Count |
|---|---|---:|
| phys_sci | engi_tech | 276 |
| engi_tech | phys_sci | 267 |
| life_sci | phys_sci | 259 |
| phys_sci | life_sci | 201 |
| healh_sci | phys_sci | 182 |

### Interpretation

Many mistakes were **understandable cross-disciplinary errors**, especially at the boundaries between:
- `phys_sci` and `engi_tech`
- `life_sci` and `phys_sci`
- `healh_sci` and `phys_sci`

Examples from the notebook suggest the model often confuses:
- method-heavy engineering papers with physical science,
- simulation-heavy life science papers with physical science,
- interdisciplinary domain papers whose vocabulary overlaps multiple labels.

Out of **1,960** test errors, only **7** had confidence at or above **0.80**, which suggests most mistakes were not highly confident misses. In other words, the model usually struggles on genuinely ambiguous examples rather than obviously easy ones.

## Future improvements

Based on the error patterns and TA feedback, the next iterations of this project would focus on targeted improvements rather than random model changes:

- Make **class imbalance** more explicit in the final interpretation and test whether class weighting helps.
- Compare tokens overrepresented in **misclassified** samples versus **correctly classified** samples.
- Add targeted **bigrams / phrase features** for the highest-frequency confusion pairs.
- Remove or downweight tokens that appear strongly across multiple classes and carry weak discriminative value.
- Consider confidence calibration if confidence-based triage is part of the deployment workflow.
- Refactor reusable notebook code into `src/` modules for a more production-style repository.

## Repository structure

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── assets/
│   ├── class_distribution.png
│   ├── field_comparison_macro_precision.png
│   └── model_comparison_macro_precision.png
├── data/
│   └── README.md
├── notebooks/
│   └── research_article_subject_tagging.ipynb
├── reports/
│   └── research_article_subject_tagging_report.html
└── results/
    ├── example_confusion_pairs.csv
    ├── field_comparison_validation.csv
    ├── final_classification_report.csv
    ├── final_test_metrics.csv
    ├── high_confidence_errors.csv
    ├── model_comparison_validation.csv
    ├── subject_counts.csv
    ├── top_confusion_pairs.csv
    └── top_features_by_class.csv
```

## How to run

### Option 1: Open the notebook directly
Open:

```text
notebooks/research_article_subject_tagging.ipynb
```

The notebook downloads the course-provided dataset automatically.

### Option 2: Reproduce locally

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Then open Jupyter Notebook or JupyterLab and run:

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

## Files worth opening first

If you are browsing this repository for the first time, start here:

1. `README.md`
2. `results/model_comparison_validation.csv`
3. `results/final_classification_report.csv`
4. `reports/research_article_subject_tagging_report.html`
5. `notebooks/research_article_subject_tagging.ipynb`

## Portfolio-ready summary

Built a leakage-safe non-deep-learning NLP pipeline to tag research articles into five subject areas using titles and abstracts. Compared Naive Bayes, Logistic Regression, and Linear SVM; selected Linear SVM + TF-IDF as the best model; achieved **0.7483 macro precision** and **0.7394 macro F1** on a held-out test set; and used confusion-pair and example-level error analysis to study cross-disciplinary failure modes.
