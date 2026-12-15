# DataRevive AI
### Target-Driven Intelligent Data Cleaning and Recovery Engine

**Problem Statement:** PS20 - Automated Data Cleaning and Recovery Engine

## 1. Overview

DataRevive AI is an intelligent data-cleaning project designed to help users identify data-quality issues, clean datasets, assess data quality and evaluate the impact of preprocessing on machine-learning performance.

## 2. Problem Statement

Real-world datasets can contain:
- Missing values
- Duplicate records
- Invalid numerical values
- Inconsistent categorical values
- Data-quality issues affecting machine-learning evaluation

Handling these issues manually can be time-consuming.

## 3. Proposed Solution

DataRevive AI aims to provide a guided workflow covering:

1. Dataset upload and profiling.
2. Data-quality issue detection.
3. Data cleaning and recovery.
4. Data-quality assessment.
5. Target-driven machine-learning evaluation.
6. AI-assisted recommendations.
7. Cleaned dataset export and reporting.

*Feature implementation and integration are subject to verification through application testing.*

## 4. Key Objectives

- Simplify common data-cleaning tasks.
- Help users understand dataset quality.
- Support evaluation before and after cleaning.
- Reduce repetitive manual preprocessing.
- Provide a guided workflow for students and researchers.

## 5. Technology Stack

| Technology | Intended use |
|---|---|
| Python | Core development |
| Streamlit | User interface |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine-learning evaluation |
| Plotly | Data visualization |
| Gemini API | AI-assisted recommendations |
| pytest | Testing |

## 6. Dataset Experiments

Five dataset variants were prepared for controlled experiments.

| Dataset | Original records | Columns |
|---|---:|---:|
| Titanic | 891 | 12 |
| Adult Census Income | 32,561 | 15 |
| Bank Marketing | 45,211 | 17 |
| Wine Quality - Red | 1,599 | 12 |
| Wine Quality - White | 4,898 | 12 |

Artificially corrupted datasets were prepared with controlled missing values, duplicates, invalid values and inconsistent categories.

### Preliminary Validation

- Dataset verification: **53/53 checks passed**
- Titanic data preservation: **6/6 checks passed**

These results validate dataset preparation, not integrated application performance.

## 7. Proposed Architecture

User -> Streamlit Interface -> Dataset Profiling -> Cleaning Engine -> Quality Assessment -> ML Evaluation -> Results and Export

AI-assisted recommendations are planned as a supporting module. The final architecture will be verified after integration.

## 8. Repository Structure

```text
DataRevive-AI/
├── datasets/
│   └── expected_results/
├── docs/
│   ├── research_and_development.md
│   ├── system_architecture.md
│   └── dataset_documentation.md
├── tests/
│   ├── reports/
│   ├── scripts/
│   ├── dataset_inventory.md
│   ├── test_cases.txt
│   ├── test_results.csv
│   └── ml_evaluation_protocol.txt
└── README.md
```

Additional application modules will be reflected as integration progresses.

## 9. Documentation

| Document | Description |
|---|---|
| [Research and Development](docs/research_and_development.md) | Existing tools, research gap and experiments |
| [System Architecture](docs/system_architecture.md) | Proposed system architecture and workflow |
| [Dataset Documentation](docs/dataset_documentation.md) | Dataset selection, preparation and validation |
| [Dataset Inventory](tests/dataset_inventory.md) | Dataset characteristics |
| [Test Cases](tests/test_cases.txt) | Planned application test scenarios |
| [ML Evaluation Protocol](tests/ml_evaluation_protocol.txt) | Evaluation methodology |
| [Test Results](tests/test_results.csv) | Dataset and application testing status |

## 10. Testing Status

| Testing area | Status |
|---|---|
| Dataset preparation | Completed |
| Dataset verification | 53/53 PASS |
| Titanic data preservation | 6/6 PASS |
| Application integration | Pending |
| Application functional testing | Pending |
| ML evaluation testing | Pending |
| AI recommendation testing | Pending |
| Export and report testing | Pending |

## 11. Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | User interface and dashboard |
| Member 2 | Data cleaning and recovery |
| Member 3 | Machine-learning evaluation |
| Member 4 | AI recommendations |
| Member 5 | Research, documentation, architecture and testing |

## 12. Current Development Status

Dataset preparation, baseline analysis and initial verification have been completed. Individual development modules have been pushed by team members. Integration and end-to-end application testing remain pending.

## 13. Future Scope

- Improve cleaning strategies for different dataset types.
- Expand validation and recovery methods.
- Improve explainability of recommendations.
- Evaluate additional datasets.
- Improve automated reporting and reproducibility.

---

**DataRevive AI - Making Data Preparation More Understandable, Measurable and Accessible.**
