# Dataset Documentation

## 1. Overview

DataRevive AI uses multiple tabular datasets to study data-quality issues and evaluate the proposed cleaning and recovery workflow.

The experiments cover missing values, duplicate records, invalid numerical values, inconsistent categorical values and datasets with different sizes and characteristics.

## 2. Datasets Selected

| Dataset | Original Records | Columns | Target |
|---|---:|---:|---|
| Titanic | 891 | 12 | Survived |
| Adult Census Income | 32,561 | 15 | Income |
| Bank Marketing | 45,211 | 17 | y |
| Wine Quality - Red | 1,599 | 12 | Quality |
| Wine Quality - White | 4,898 | 12 | Quality |

## 3. Dataset Selection Rationale

### Titanic
Selected to examine missing values, duplicate records, invalid numerical values and inconsistent categories in a classification dataset.

### Adult Census Income
Selected because it contains numerical and categorical features, missing values and a variety of data-quality challenges.

### Bank Marketing
Selected as a larger mixed-feature dataset for testing data validation and classification-related workflows.

### Wine Quality
Red and white wine datasets were selected to examine numerical data validation and quality-related prediction tasks.

## 4. Experimental Data Preparation

Original datasets were kept separate from experimental copies.

Controlled errors were introduced into experimental copies to create reproducible test scenarios.

| Dataset | Experimental Records | Columns |
|---|---:|---:|
| Titanic | 893 | 12 |
| Adult Census Income | 32,564 | 15 |
| Bank Marketing | 45,214 | 17 |
| Wine Quality - Red | 1,601 | 12 |
| Wine Quality - White | 4,900 | 12 |

The introduced issues include:

- Missing values in selected columns.
- Duplicate records.
- Invalid numerical values, including negative or out-of-range values.
- Inconsistent categorical values and formatting.

## 5. Expected Data-Quality Issues

| Dataset | Experimental Issues |
|---|---|
| Titanic | Missing Age (182), Cabin (688), Embarked (5); 2 duplicate rows; invalid Age values; inconsistent Sex categories |
| Adult Census Income | Missing values in Age (10), Workclass (1,836), Education (5), Occupation (1,843), Native-country (583); 27 duplicate rows; invalid Age and working-hour values; inconsistent Sex categories |
| Bank Marketing | 15 missing values; 3 duplicate rows; invalid Age and Campaign values; inconsistent Job and Marital categories |
| Wine Quality - Red | 8 missing values across selected columns; 241 duplicate rows; invalid Alcohol, pH and Quality values |
| Wine Quality - White | 8 missing values across selected columns; 936 duplicate rows; invalid Alcohol, pH and Quality values |

## 6. Validation Methodology

Dataset preparation was validated using Python verification scripts.

The checks included:

1. Dataset dimensions and expected record counts.
2. Expected missing-value counts.
3. Duplicate record counts.
4. Invalid numerical values.
5. Inconsistent categorical values.
6. Preservation of original data.

Expected values were maintained separately to support reproducible verification.

## 7. Validation Results

| Validation Area | Result |
|---|---|
| Dataset verification | 53/53 PASS |
| Titanic data preservation | 6/6 PASS |
| Dataset preparation | Completed |

These results confirm the correctness of the prepared experimental datasets against the recorded expectations.

They do not represent completed testing of the integrated DataRevive AI application.

## 8. Data Preservation and ML Evaluation

The experimental workflow maintains separate original and modified datasets.

The planned ML evaluation follows a consistent train-validation split and evaluation metrics. Target columns are excluded from input features, and preprocessing is fitted only on training data.

Actual model performance comparisons will be documented after the integrated ML evaluation workflow is tested.

## 9. Limitations

- The experiments currently cover five tabular dataset variants.
- Controlled errors represent selected data-quality scenarios and do not cover every possible real-world issue.
- Dataset preparation validation does not establish the effectiveness of the final cleaning application.
- Integrated application testing and actual before-and-after ML evaluation results remain pending.

## 10. Conclusion

The selected datasets provide varied and reproducible test scenarios for studying data-quality detection, cleaning and machine-learning evaluation.

The preparation and verification results establish a baseline for subsequent integrated application testing.
