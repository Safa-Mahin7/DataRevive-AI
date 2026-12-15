\# Research and Development (R\&D)

\## DataRevive AI – Target-Driven Intelligent Data Cleaning and Recovery Engine



\## 1. Introduction



Data quality plays an important role in data analysis and machine learning. Real-world datasets may contain missing values, duplicate records, inconsistent categories, invalid values and other data-quality issues. These problems can affect the reliability of analysis and machine-learning results.



DataRevive AI aims to provide a guided workflow for understanding datasets, identifying data-quality issues, cleaning data and evaluating the resulting dataset.



\## 2. Research Objectives



The research and development phase focuses on:



\- Studying commonly used data-cleaning tools and techniques.

\- Understanding the limitations and use cases of existing approaches.

\- Identifying opportunities to simplify the data-cleaning workflow.

\- Selecting representative datasets for controlled experiments.

\- Developing a reproducible methodology for evaluating data quality and cleaning results.



\## 3. Study of Existing Tools



\### 3.1 Microsoft Excel



Excel supports sorting, filtering, duplicate removal and basic data correction.



\*\*Observation:\*\* It is accessible for beginners and suitable for smaller, straightforward cleaning tasks. Complex or repeated workflows may require several manual operations.



\### 3.2 Python Pandas



Pandas provides programmatic operations for handling missing values, duplicate records, data transformations and inconsistent values.



\*\*Observation:\*\* It supports flexible and reproducible cleaning workflows, but users need programming knowledge and must define appropriate cleaning logic.



\### 3.3 OpenRefine



OpenRefine supports data exploration, clustering, text normalization and correction of inconsistent values.



\*\*Observation:\*\* It is useful for exploring and cleaning messy datasets, particularly when working with inconsistent text values. Users still need to configure and review transformations.



\### 3.4 Scikit-learn



Scikit-learn provides preprocessing techniques such as imputation, encoding, scaling and machine-learning pipelines.



\*\*Observation:\*\* It is useful for preparing data for machine learning. Its primary focus is ML preprocessing rather than providing a complete general-purpose data-cleaning workflow.



\## 4. Comparative Analysis



| Tool | Main capabilities | Consideration |

|---|---|---|

| Excel | Filtering, sorting, duplicate removal | Complex workflows can require manual effort |

| Pandas | Programmatic data cleaning and transformation | Requires Python knowledge |

| OpenRefine | Data exploration and text clustering | Requires user configuration and review |

| Scikit-learn | ML preprocessing and pipelines | Primarily focused on ML preparation |



The tools provide valuable capabilities for different data-cleaning requirements. The research opportunity is to connect these activities through a guided workflow.



\## 5. Identified Research Gap



Based on the comparative study, DataRevive AI explores an integrated workflow that connects:



\- Dataset understanding and profiling.

\- Detection of common data-quality issues.

\- Data cleaning and recovery.

\- Data-quality assessment.

\- Machine-learning evaluation using a target variable.

\- AI-assisted recommendations.



The aim is to reduce the need to move between separate tools for these stages while keeping the cleaning process understandable and measurable.



This is a project design opportunity identified through the study, not a claim that existing tools cannot perform these tasks.



\## 6. Proposed Solution and Unique Selling Proposition



DataRevive AI proposes a target-driven data-cleaning workflow.



Its intended distinguishing aspects are:



1\. A guided process from dataset upload to cleaned-data export.

2\. Detection and handling of multiple categories of data-quality issues.

3\. Assessment of data quality before and after cleaning.

4\. Machine-learning evaluation using the selected target column.

5\. AI-assisted suggestions to support dataset understanding and cleaning decisions.



The actual availability of each feature will be confirmed through integrated application testing.



\## 7. Dataset Selection



Five dataset variants were selected to study different data characteristics and cleaning scenarios.



| Dataset | Original records | Columns | Purpose |

|---|---:|---:|---|

| Titanic | 891 | 12 | Missing values, duplicates and categorical inconsistencies |

| Adult Census Income | 32,561 | 15 | Mixed data types and naturally occurring missing values |

| Bank Marketing | 45,211 | 17 | Larger classification dataset |

| Wine Quality – Red | 1,599 | 12 | Numerical validation and regression/classification |

| Wine Quality – White | 4,898 | 12 | Numerical validation and a larger dataset |



The datasets were selected to provide a range of numerical and categorical features, dataset sizes and target-variable types.



\## 8. Experimental Methodology



The experimental process includes:



1\. Preserve the original datasets.

2\. Create separate artificial datasets with controlled data-quality issues.

3\. Record the expected characteristics of the artificial datasets.

4\. Run verification scripts to compare actual characteristics with expected values.

5\. Record baseline dataset properties before cleaning.

6\. Use the prepared datasets for application-level testing after integration.



Controlled issues include missing values, duplicate records, invalid numerical values and inconsistent categories.



Original datasets and artificially corrupted datasets are kept separate to support reproducibility and data-preservation checks.



\## 9. Preliminary Experimental Results



Dataset preparation and verification produced the following results:



| Dataset | Verification result |

|---|---:|

| Titanic | 10/10 PASS |

| Adult Census Income | 13/13 PASS |

| Wine Quality – Red | 9/9 PASS |

| Wine Quality – White | 9/9 PASS |

| Bank Marketing | 12/12 PASS |

| \*\*Total\*\* | \*\*53/53 PASS\*\* |



Titanic data-preservation checks also achieved 6/6 PASS.



These results validate dataset preparation, controlled corruption and verification. They do not represent the performance of the integrated DataRevive AI application.



\## 10. User Survey



A survey titled \*\*"Understanding Dataset Cleaning Challenges Among Students and Faculty"\*\* was prepared to understand:



\- How frequently students and faculty work with datasets.

\- Common data-quality issues they encounter.

\- Tools they currently use.

\- Difficulties faced during data cleaning.

\- Their interest in an integrated data-cleaning solution.

\- Features they consider most useful.



\*\*Survey analysis: Pending collection of genuine responses.\*\*



The findings and charts will be added after the responses have been collected and analysed.



\## 11. R\&D Conclusion



The research phase examined existing data-cleaning approaches, identified an opportunity for a guided and integrated workflow, and established a reproducible dataset experimentation process.



The prepared datasets provide a foundation for evaluating the proposed system. Further application-level testing is required to establish the effectiveness of the implemented cleaning, quality-assessment and machine-learning evaluation features.

