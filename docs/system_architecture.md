\# System Architecture

\## DataRevive AI – Target-Driven Intelligent Data Cleaning and Recovery Engine



\## 1. Introduction



DataRevive AI follows a modular architecture designed to support dataset profiling, data-quality issue detection, cleaning, quality assessment and target-driven machine-learning evaluation.



The system is intended to provide users with a guided process from dataset upload to cleaned-data export.



\*\*Architecture status:\*\* Proposed high-level architecture. Final module connections and implementation details will be verified after integration.



\## 2. High-Level System Architecture



```text

&#x20;                USER

&#x20;                  |

&#x20;                  v

&#x20;         STREAMLIT USER INTERFACE

&#x20;                  |

&#x20;                  v

&#x20;         DATASET UPLOAD \& PROFILING

&#x20;                  |

&#x20;                  v

&#x20;         DATA VALIDATION \& DETECTION

&#x20;                  |

&#x20;                  v

&#x20;         DATA CLEANING ENGINE

&#x20;                  |

&#x20;                  v

&#x20;         DATA QUALITY ASSESSMENT

&#x20;                  |

&#x20;                  v

&#x20;         ML EVALUATION ENGINE

&#x20;                  |

&#x20;                  v

&#x20;         RESULTS \& DATA EXPORT

&#x20;                  |

&#x20;                  v

&#x20;             FINAL OUTPUT





&#x20;      AI RECOMMENDATION MODULE

&#x20;         (Supporting Module)

&#x20;                  |

&#x20;         Dataset understanding,

&#x20;         cleaning suggestions and

&#x20;         recommendations

```



\## 3. Major System Components



\### 3.1 User Interface Module



\*\*Technology:\*\* Python, Streamlit



Responsibilities:

\- Provide the user-facing application interface.

\- Support dataset upload.

\- Display dataset information and results.

\- Present visualizations and cleaning summaries.



\*\*Assigned member:\*\* Member 1



\### 3.2 Data Cleaning and Recovery Module



\*\*Technology:\*\* Python, Pandas, NumPy



Responsibilities:

\- Identify data-quality issues.

\- Handle missing values.

\- Detect duplicate records.

\- Identify invalid and inconsistent values.

\- Apply suitable cleaning and recovery operations.

\- Support data-quality assessment.



\*\*Assigned member:\*\* Member 2



\### 3.3 Machine-Learning Evaluation Module



\*\*Technology:\*\* Python, Scikit-learn



Responsibilities:

\- Identify the selected target variable.

\- Prepare eligible input features.

\- Evaluate model performance.

\- Compare results before and after cleaning.

\- Report appropriate evaluation metrics.



\*\*Assigned member:\*\* Member 3



\### 3.4 AI Recommendation Module



\*\*Technology:\*\* Gemini API



Responsibilities:

\- Support dataset understanding.

\- Generate AI-assisted cleaning recommendations.

\- Suggest relevant datasets or related resources through the planned integration.



\*\*Assigned member:\*\* Member 4



\### 3.5 Research, Documentation and Testing



Responsibilities:

\- Research existing data-cleaning approaches.

\- Prepare and validate experimental datasets.

\- Document system architecture and workflows.

\- Develop test cases.

\- Perform integrated application testing.

\- Record testing results and defects.



\*\*Assigned member:\*\* Member 5



\## 4. End-to-End Data Flow



The proposed workflow consists of the following stages:



1\. \*\*Dataset Upload:\*\* The user provides a dataset through the interface.

2\. \*\*Dataset Profiling:\*\* The system examines dataset dimensions, columns, data types and basic characteristics.

3\. \*\*Issue Detection:\*\* Data-quality issues such as missing values, duplicates and invalid values are identified.

4\. \*\*Data Cleaning:\*\* Suitable cleaning and recovery operations are applied.

5\. \*\*Quality Assessment:\*\* Dataset quality is assessed using the implemented quality evaluation method.

6\. \*\*ML Evaluation:\*\* The selected target variable is used to evaluate model performance before and after cleaning, where supported.

7\. \*\*AI Recommendations:\*\* The recommendation module provides supporting suggestions through its planned integration.

8\. \*\*Results and Export:\*\* The user reviews results and exports the cleaned dataset and supported reports.



\## 5. Technology Architecture



| Layer | Technology | Purpose |

|---|---|---|

| Presentation | Streamlit | User interface |

| Data processing | Pandas, NumPy | Dataset handling |

| ML evaluation | Scikit-learn | Model evaluation |

| Visualization | Plotly | Charts and visual analysis |

| AI assistance | Gemini API | Recommendations |

| Programming | Python | Core development |

| Testing | pytest | Automated tests |



\## 6. Data Preservation and ML Evaluation Considerations



The system's evaluation process should follow these principles:



\- Preserve the original dataset separately.

\- Avoid modifying the original target variable unintentionally.

\- Exclude the target column from input features.

\- Avoid using identifier columns such as PassengerId as predictive features.

\- Fit preprocessing transformations only on training data.

\- Apply fitted transformations to validation data.

\- Use consistent data splits and metrics when comparing original and cleaned datasets.

\- Record actual results without assuming that cleaning always improves model performance.



\## 7. Testing and Validation Flow



Testing is planned at two levels.



\### Level 1: Dataset Preparation Validation



Completed checks include:



\- Dataset shape and expected record counts.

\- Expected missing-value counts.

\- Duplicate record counts.

\- Invalid numerical values.

\- Inconsistent categorical values.

\- Original dataset preservation.



Recorded results:

\- Dataset verification: 53/53 PASS.

\- Titanic data preservation: 6/6 PASS.



\### Level 2: Integrated Application Validation



Pending integration:



\- Dataset upload.

\- Issue detection.

\- Data cleaning and recovery.

\- Quality score calculation.

\- ML evaluation.

\- AI recommendations.

\- CSV export.

\- Final report generation.



\## 8. Architecture Limitations and Future Improvements



The final implementation may differ from the proposed architecture based on the actual integration of individual modules.



Future improvements may include:



\- More advanced cleaning strategies.

\- Support for additional dataset formats.

\- Improved explainability of cleaning operations.

\- More comprehensive ML evaluation.

\- Enhanced reporting and reproducibility.



\## 9. Conclusion



The proposed modular architecture separates the user interface, data-cleaning operations, machine-learning evaluation and AI-assisted recommendations.



This structure is intended to make DataRevive AI easier to develop, test and extend. The final architecture will be updated after integration and end-to-end validation.

