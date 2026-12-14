
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DataRevive AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL UI STYLING
# ==========================================

st.markdown("""
<style>

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    h1 {
        color: #22D3EE !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            135deg, #162033, #1E293B
        );
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        color: #22D3EE;
        font-weight: 700;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(
            90deg, #0891B2, #2563EB
        );
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        min-height: 45px;
    }

    .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid #0891B2;
        font-weight: 600;
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #0891B2;
        border-radius: 15px;
        padding: 20px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }

    hr {
        border-color: #334155;
    }

</style>
""", unsafe_allow_html=True)



# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_percentage(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 DataRevive AI")
    st.caption("Intelligent Data Recovery Engine")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Dataset Overview",
            "Data Quality",
            "Smart Cleaning",
            "ML Optimization",
            "Dataset Recommendations",
            "Export Results"
        ]
    )

    st.divider()

    if "original_df" in st.session_state:
        st.success("Dataset loaded")

        st.caption(
            st.session_state.get("dataset_name", "")
        )
    else:
        st.info("No dataset uploaded")

    st.divider()
    st.caption("Hackathon | Problem Statement 20")


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("🧠 DataRevive AI")

    st.subheader(
        "Target-Driven Intelligent Data Cleaning "
        "and Recovery Engine"
    )

    st.write(
        "Transform unreliable datasets into clean, "
        "high-quality and machine-learning-ready data."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.info("🔍 Intelligent Error Detection")
    col2.info("🧹 Smart Data Cleaning")
    col3.info("📈 ML Performance Optimization")

    st.subheader("Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.error("The uploaded dataset is empty.")

            else:

                previous_df = st.session_state.get(
                    "original_df"
                )

                if (
                    previous_df is None
                    or not previous_df.equals(df)
                ):

                    for key in [
                        "cleaning_result",
                        "ml_result",
                        "ml_config",
                        "detection_result",
                        "ai_context",
                        "recommendation_result"
                    ]:
                        st.session_state.pop(key, None)

                st.session_state["original_df"] = df

                st.session_state["dataset_name"] = (
                    uploaded_file.name
                )

                st.success(
                    "Dataset uploaded successfully!"
                )

        except Exception as e:

            st.error(f"Unable to read dataset: {e}")

    if "original_df" in st.session_state:

        df = st.session_state["original_df"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Rows", len(df))

        c2.metric("Total Columns", len(df.columns))

        c3.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )


# ==========================================
# DATASET OVERVIEW
# ==========================================

elif page == "Dataset Overview":

    st.title("📊 Dataset Overview")

    st.caption(
        "Explore and understand your uploaded dataset"
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(df))

        c2.metric("Total Columns", len(df.columns))

        c3.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        c4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        st.divider()

        tab1, tab2, tab3, tab4 = st.tabs([
            "Data Preview",
            "Column Analysis",
            "Statistics",
            "Visualizations"
        ])

        with tab1:

            st.subheader("Original Dataset")

            st.dataframe(
                df,
                use_container_width=True
            )

        with tab2:

            st.subheader("Column Information")

            column_info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": df.nunique().values,
                "Missing Percentage": (
                    df.isna().mean() * 100
                ).round(2).values
            })

            st.dataframe(
                column_info,
                use_container_width=True,
                hide_index=True
            )

        with tab3:

            st.subheader("Descriptive Statistics")

            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

        with tab4:

            st.subheader("Missing Values Analysis")

            missing = df.isna().sum().reset_index()

            missing.columns = [
                "Column",
                "Missing Values"
            ]

            fig = px.bar(
                missing,
                x="Column",
                y="Missing Values",
                color="Missing Values",
                color_continuous_scale="Reds",
                title="Missing Values by Column"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Data Type Distribution")

            types = (
                df.dtypes.astype(str)
                .value_counts()
                .reset_index()
            )

            types.columns = ["Data Type", "Count"]

            fig = px.pie(
                types,
                names="Data Type",
                values="Count",
                hole=0.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Numerical Data Distribution")

            numeric_columns = df.select_dtypes(
                include=np.number
            ).columns.tolist()

            if numeric_columns:

                selected_column = st.selectbox(
                    "Select numerical column",
                    numeric_columns
                )

                fig = px.histogram(
                    df,
                    x=selected_column,
                    title=f"Distribution of {selected_column}",
                    marginal="box"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No numerical columns available."
                )


# ==========================================
# DATA QUALITY DASHBOARD
# ==========================================

elif page == "Data Quality":

    st.title("🔍 Data Quality Dashboard")

    st.caption(
        "Identify data quality issues before cleaning"
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        total_cells = df.size

        missing_count = int(
            df.isna().sum().sum()
        )

        duplicate_count = int(
            df.duplicated().sum()
        )

        completeness = (
            (1 - missing_count / total_cells) * 100
            if total_cells > 0 else 0
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Data Completeness",
            f"{completeness:.2f}%"
        )

        c2.metric(
            "Missing Values",
            missing_count
        )

        c3.metric(
            "Duplicate Records",
            duplicate_count
        )

        st.divider()

        st.subheader("Data Completeness")

        st.progress(completeness / 100)

        st.caption(
            f"{total_cells - missing_count} out of "
            f"{total_cells} cells contain values."
        )

        st.divider()

        st.subheader("Detected Basic Issues")

        issues = pd.DataFrame({
            "Issue": [
                "Missing Values",
                "Duplicate Records"
            ],
            "Count": [
                missing_count,
                duplicate_count
            ]
        })

        fig = px.bar(
            issues,
            x="Issue",
            y="Count",
            color="Issue",
            text="Count",
            title="Detected Data Issues"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        tab1, tab2, tab3 = st.tabs([
            "Missing Values",
            "Duplicate Records",
            "Advanced Detection"
        ])

        with tab1:

            st.subheader(
                "Records with Missing Values"
            )

            missing_rows = df[
                df.isna().any(axis=1)
            ]

            if missing_rows.empty:

                st.success(
                    "No missing values detected."
                )

            else:

                st.dataframe(
                    missing_rows,
                    use_container_width=True
                )

        with tab2:

            st.subheader("Duplicate Records")

            duplicates = df[
                df.duplicated(keep=False)
            ]

            if duplicates.empty:

                st.success(
                    "No duplicate records detected."
                )

            else:

                st.dataframe(
                    duplicates,
                    use_container_width=True
                )

        with tab3:

            st.subheader(
                "Intelligent Error Detection"
            )

            if st.button(
                "Run Advanced Detection",
                type="primary"
            ):

                st.session_state.pop(
                    "detection_result", None
                )

                try:

                    from cleaning import detect_errors

                    with st.spinner(
                        "Analyzing dataset..."
                    ):

                        result = detect_errors(
                            df.copy(deep=True),
                            context=st.session_state.get("ai_context")
                        )

                    st.session_state[
                        "detection_result"
                    ] = result

                    st.success(
                        "Advanced detection completed!"
                    )

                except ModuleNotFoundError as e:

                    st.warning(
                        f"Cleaning engine or dependency "
                        f"not available: {e.name}"
                    )

                except Exception as e:

                    st.error(
                        f"Detection failed: {e}"
                    )

            if "detection_result" in st.session_state:

                result = st.session_state[
                    "detection_result"
                ]

                st.metric(
                    "Overall Quality Score",
                    f"{result['quality_score']:.2f}%"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Outliers",
                    result.get("outlier_count", 0)
                )

                c2.metric(
                    "Corrupted Values",
                    result.get("corrupted_count", 0)
                )

                c3.metric(
                    "Inconsistent Values",
                    result.get("inconsistent_count", 0)
                )

                c4.metric(
                    "Logical Errors",
                    result.get("logical_error_count", 0)
                )

                errors = result.get("errors", [])

                if errors:

                    st.dataframe(
                        pd.DataFrame(errors),
                        use_container_width=True
                    )

                else:

                    st.info("No detailed errors reported.")

            else:

                st.info(
                    "Advanced detection requires "
                    "Member 2's cleaning engine."
                )


# ==========================================
# SMART CLEANING
# ==========================================

elif page == "Smart Cleaning":

    st.title("🧹 Smart Data Cleaning")

    st.caption(
        "Detect, recover and improve dataset quality "
        "without modifying the original dataset."
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Original Rows", len(df))

        c2.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        c3.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        st.divider()

        st.subheader("Cleaning Configuration")

        strategy_options = {
            "Median Imputation": "median",
            "Mean Imputation": "mean",
            "KNN Imputation": "knn"
        }

        selected_strategy = st.selectbox(
            "Select missing value recovery strategy",
            list(strategy_options.keys())
        )

        strategy = strategy_options[selected_strategy]

        descriptions = {
            "median": (
                "Uses the median value. Suitable for "
                "numerical data containing outliers."
            ),
            "mean": (
                "Uses the average value. Suitable for "
                "reasonably symmetric numerical data."
            ),
            "knn": (
                "Estimates missing values using "
                "similar records in the dataset."
            )
        }

        st.info(descriptions[strategy])

        st.subheader("Cleaning Capabilities")

        col1, col2 = st.columns(2)

        with col1:

            st.write("• Missing value recovery")
            st.write("• Duplicate detection")
            st.write("• Formatting standardization")

        with col2:

            st.write("• Corrupted value detection")
            st.write("• Outlier identification")
            st.write("• Logical error verification")

        st.caption(
            "Uncertain corrections and outliers "
            "require review rather than automatic removal."
        )

        if st.button(
            "Start Smart Cleaning",
            type="primary",
            use_container_width=True
        ):

            st.session_state.pop(
                "cleaning_result", None
            )

            try:

                from cleaning import clean_dataset

                with st.spinner(
                    "Cleaning your dataset..."
                ):

                    result = clean_dataset(
                        df.copy(deep=True),
                        strategy=strategy,
                        target_column=None,
                        context=st.session_state.get("ai_context")
                    )

                st.session_state[
                    "cleaning_result"
                ] = result

                st.success(
                    "Cleaning completed successfully!"
                )

            except ModuleNotFoundError as e:

                st.warning(
                    f"Cleaning engine or dependency "
                    f"not available: {e.name}"
                )

            except Exception as e:

                st.error(f"Cleaning failed: {e}")

        if "cleaning_result" in st.session_state:

            result = st.session_state[
                "cleaning_result"
            ]

            cleaned_df = result["cleaned_df"]

            st.divider()

            st.subheader("Cleaning Results")

            st.caption(
                "Applied strategy: "
                + str(result.get("strategy", "Unknown"))
            )

            before = result["quality_before"]
            after = result["quality_after"]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Quality Before",
                f"{before:.2f}%"
            )

            c2.metric(
                "Quality After",
                f"{after:.2f}%"
            )

            c3.metric(
                "Quality Improvement",
                f"{after - before:+.2f} pp"
            )

            comparison = pd.DataFrame({
                "Stage": [
                    "Before Cleaning",
                    "After Cleaning"
                ],
                "Quality Score": [before, after]
            })

            fig = px.bar(
                comparison,
                x="Stage",
                y="Quality Score",
                color="Stage",
                text="Quality Score"
            )

            fig.update_yaxes(range=[0, 100])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            tab1, tab2, tab3, tab4 = st.tabs([
                "Original Dataset",
                "Cleaned Dataset",
                "Correction History",
                "Manual Review"
            ])

            with tab1:

                st.dataframe(
                    df,
                    use_container_width=True
                )

            with tab2:

                st.dataframe(
                    cleaned_df,
                    use_container_width=True
                )

            with tab3:

                corrections = result.get(
                    "corrections", []
                )

                if corrections:

                    st.dataframe(
                        pd.DataFrame(corrections),
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No corrections recorded."
                    )

            with tab4:

                uncertain = result.get(
                    "uncertain_errors", []
                )

                if uncertain:

                    st.dataframe(
                        pd.DataFrame(uncertain),
                        use_container_width=True
                    )

                else:

                    st.success(
                        "No uncertain errors reported."
                    )

            st.download_button(
                "Download Cleaned Dataset",
                data=cleaned_df.to_csv(index=False),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )


# ==========================================
# ML OPTIMIZATION
# ==========================================

elif page == "ML Optimization":

    st.title("📈 Target-Driven ML Optimization")

    st.caption(
        "Identify the best data cleaning strategy "
        "to improve machine learning performance."
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        st.subheader("Model Configuration")

        st.info(
            "Currently supports classification tasks."
        )

        col1, col2 = st.columns(2)

        with col1:

            target_column = st.selectbox(
                "Select Target Column",
                df.columns.tolist(),
                index=None,
                placeholder="Choose prediction column"
            )

        with col2:

            algorithms = {
                "Random Forest": "random_forest",
                "Decision Tree": "decision_tree",
                "Logistic Regression": "logistic_regression"
            }

            selected_algorithm = st.selectbox(
                "Select ML Algorithm",
                list(algorithms.keys())
            )

            algorithm = algorithms[selected_algorithm]

        desired_accuracy = st.slider(
            "Desired Accuracy (%)",
            min_value=50,
            max_value=100,
            value=90,
            step=1
        )

        st.caption(
            "The desired accuracy is a goal, "
            "not a guaranteed result."
        )

        st.divider()

        st.subheader("Optimization Strategies")

        c1, c2, c3 = st.columns(3)

        c1.info("Mean Imputation")
        c2.info("Median Imputation")
        c3.info("KNN Imputation")

        st.write(
            "The optimization engine compares these "
            "strategies using validation performance."
        )

        if target_column is not None:

            st.subheader("Target Column Analysis")

            target_counts = (
                df[target_column]
                .value_counts()
                .reset_index()
            )

            target_counts.columns = [
                "Class", "Count"
            ]

            target_counts["Class"] = (
                target_counts["Class"].astype(str)
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Unique Classes",
                df[target_column].nunique()
            )

            c2.metric(
                "Missing Target Values",
                int(
                    df[target_column].isna().sum()
                )
            )

            fig = px.bar(
                target_counts.head(30),
                x="Class",
                y="Count",
                color="Class",
                title="Target Class Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        current_config = (
            target_column,
            algorithm,
            desired_accuracy
        )

        if st.button(
            "Start ML Optimization",
            type="primary",
            use_container_width=True
        ):

            st.session_state.pop("ml_result", None)
            st.session_state.pop("ml_config", None)

            if target_column is None:

                st.warning(
                    "Please select a target column."
                )

            elif df[target_column].nunique() < 2:

                st.error(
                    "The target must contain at least "
                    "two distinct classes."
                )

            else:

                try:

                    from ml_engine import optimize_dataset

                    with st.spinner(
                        "Comparing cleaning strategies..."
                    ):

                        result = optimize_dataset(
                            df.copy(deep=True),
                            target_column=target_column,
                            algorithm=algorithm,
                            target_accuracy=(
                                desired_accuracy / 100
                            ),
                            context=st.session_state.get("ai_context")
                        )

                    if result.get("error"):

                        st.error(result["error"])

                    else:

                        st.session_state[
                            "ml_result"
                        ] = result

                        st.session_state[
                            "ml_config"
                        ] = current_config

                        st.success(
                            "Optimization completed!"
                        )

                except ModuleNotFoundError as e:

                    st.warning(
                        f"ML engine or dependency "
                        f"not available: {e.name}"
                    )

                except Exception as e:

                    st.error(
                        f"Optimization failed: {e}"
                    )

        if (
            "ml_result" in st.session_state
            and st.session_state.get("ml_config")
            == current_config
        ):

            result = st.session_state["ml_result"]

            st.divider()

            st.subheader("Optimization Results")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Baseline Validation Accuracy",
                format_percentage(
                    result.get("baseline_accuracy")
                )
            )

            c2.metric(
                "Best Validation Accuracy",
                format_percentage(
                    result.get("best_accuracy")
                )
            )

            c3.metric(
                "Desired Accuracy",
                f"{desired_accuracy}%"
            )

            baseline = result.get("baseline_accuracy")
            best = result.get("best_accuracy")

            if baseline is not None and best is not None:

                st.metric(
                    "Validation Accuracy Improvement",
                    f"{(best - baseline) * 100:+.2f} pp"
                )

            st.subheader("Best Cleaning Strategy")

            st.write(
                str(
                    result.get("best_strategy")
                    or "N/A"
                ).upper()
            )

            st.subheader("Validation F1 Scores")

            c1, c2 = st.columns(2)

            c1.metric(
                "Baseline Macro F1",
                format_percentage(
                    result.get("baseline_f1")
                )
            )

            c2.metric(
                "Best Macro F1",
                format_percentage(
                    result.get("best_f1")
                )
            )

            st.subheader("Final Test Performance")

            c1, c2 = st.columns(2)

            c1.metric(
                "Test Accuracy",
                format_percentage(
                    result.get("test_accuracy")
                )
            )

            c2.metric(
                "Test Macro F1 Score",
                format_percentage(
                    result.get("test_f1")
                )
            )

            if result.get("test_accuracy") is None:

                st.warning(
                    "Final test performance is unavailable."
                )

            elif result.get("target_achieved"):

                st.success(
                    "Desired accuracy achieved "
                    "on the held-out test dataset!"
                )

            else:

                st.warning(
                    "Desired accuracy was not achieved "
                    "on the held-out test dataset."
                )

            st.subheader("Strategy Comparison")

            strategies = result.get(
                "strategy_results", []
            )

            if strategies:

                comparison = pd.DataFrame(strategies)

                st.dataframe(
                    comparison,
                    use_container_width=True
                )

                required_columns = {
                    "strategy",
                    "accuracy",
                    "macro_f1"
                }

                if required_columns.issubset(
                    comparison.columns
                ):

                    chart_data = comparison.copy()

                    chart_data["accuracy"] = (
                        pd.to_numeric(
                            chart_data["accuracy"],
                            errors="coerce"
                        ) * 100
                    )

                    chart_data["macro_f1"] = (
                        pd.to_numeric(
                            chart_data["macro_f1"],
                            errors="coerce"
                        ) * 100
                    )

                    fig = px.bar(
                        chart_data,
                        x="strategy",
                        y=["accuracy", "macro_f1"],
                        barmode="group",
                        title="Validation Performance Comparison",
                        labels={"value": "Score (%)"}
                    )

                    fig.update_yaxes(range=[0, 100])

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            st.subheader("Limitations")

            limitations = result.get(
                "limitations", []
            )

            if limitations:

                for limitation in limitations:

                    st.write(f"• {limitation}")

            else:

                st.info(
                    "No additional limitations reported."
                )

            if result.get("recommend_external_data"):

                st.info(
                    "Additional relevant datasets may help. "
                    "Visit the Dataset Recommendations page."
                )


# ==========================================
# DATASET RECOMMENDATIONS
# ==========================================


elif page == "Dataset Recommendations":

    st.title("🌐 AI Dataset Understanding & Recommendations")

    st.caption(
        "Understand your dataset and discover relevant "
        "external datasets using Gemini AI and Kaggle."
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        st.subheader("Dataset Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", len(df))
        c2.metric("Columns", len(df.columns))
        c3.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        purpose = st.text_area(
            "Dataset Purpose (Optional)",
            placeholder=(
                "Example: Predict employee performance "
                "using demographic and employment data."
            )
        )

        target_options = [None] + df.columns.tolist()

        target_column = st.selectbox(
            "Target Column (Optional)",
            target_options,
            format_func=lambda x: (
                "Not selected" if x is None else x
            )
        )

        metadata = {
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "rows": len(df),
            "column_count": len(df.columns),
            "purpose": purpose,
            "target_column": target_column
        }

        st.divider()

        st.subheader("AI Dataset Understanding")

        if st.button(
            "Analyze Dataset with Gemini",
            type="primary",
            use_container_width=True
        ):

            st.session_state.pop("ai_context", None)
            st.session_state.pop("recommendation_result", None)

            try:

                from ai_recommendation import understand_dataset

                with st.spinner(
                    "Gemini is analyzing dataset metadata..."
                ):

                    result = understand_dataset(metadata)

                if result.get("error"):

                    st.warning(result["error"])

                else:

                    st.session_state["ai_context"] = result

                    st.success(
                        "AI dataset analysis completed!"
                    )

            except ModuleNotFoundError as e:

                st.warning(
                    f"AI module or dependency "
                    f"not available: {e.name}"
                )

            except Exception as e:

                st.error(f"AI analysis failed: {e}")

        if "ai_context" in st.session_state:

            context = st.session_state["ai_context"]

            c1, c2 = st.columns(2)

            c1.metric(
                "Detected Domain",
                context.get("domain") or "Unknown"
            )

            c2.metric(
                "Possible ML Task",
                context.get("possible_task") or "Unknown"
            )

            st.subheader("Dataset Purpose")

            st.write(
                context.get("purpose")
                or "Purpose not identified."
            )

            st.subheader("Attribute Understanding")

            attributes = context.get("attributes", [])

            if attributes:
                st.write(attributes)
            else:
                st.info("No attributes identified.")

            st.subheader("Suggested Logical Rules")

            rules = context.get("logical_rules", [])

            if rules:

                for rule in rules:
                    st.write(rule)

                st.warning(
                    "AI-generated rules are suggestions "
                    "and must be verified before applying "
                    "any corrections."
                )

            else:

                st.info("No logical rules suggested.")

        st.divider()

        st.subheader("External Dataset Recommendations")

        ml_result = st.session_state.get("ml_result")

        if ml_result is None:

            st.info(
                "Complete ML Optimization first to "
                "determine whether additional data is needed."
            )

        elif not ml_result.get("recommend_external_data"):

            st.success(
                "The optimization engine has not identified "
                "a need for external datasets."
            )

        else:

            limitations = ml_result.get("limitations", [])

            st.warning(
                "The optimization engine has identified "
                "limitations that additional data may help address."
            )

            for limitation in limitations:

                st.write(f"• {limitation}")

            if st.button(
                "Find Relevant Datasets",
                type="primary",
                use_container_width=True
            ):

                st.session_state.pop(
                    "recommendation_result", None
                )

                try:

                    from ai_recommendation import recommend_datasets

                    search_metadata = metadata.copy()

                    ml_config = st.session_state.get("ml_config")

                    if ml_config:
                        search_metadata["target_column"] = ml_config[0]

                    with st.spinner(
                        "Searching for relevant datasets..."
                    ):

                        result = recommend_datasets(
                            search_metadata,
                            limitations
                        )

                    if result.get("error"):

                        st.warning(result["error"])

                    else:

                        st.session_state[
                            "recommendation_result"
                        ] = result

                except ModuleNotFoundError as e:

                    st.warning(
                        f"Recommendation module or dependency "
                        f"not available: {e.name}"
                    )

                except Exception as e:

                    st.error(
                        f"Dataset search failed: {e}"
                    )

            if "recommendation_result" in st.session_state:

                result = st.session_state[
                    "recommendation_result"
                ]

                recommendations = result.get(
                    "recommendations", []
                )

                if recommendations:

                    for dataset in recommendations:

                        with st.container(border=True):

                            st.subheader(
                                dataset.get("name", "Dataset")
                            )

                            st.caption(
                                dataset.get("source", "Kaggle")
                            )

                            st.metric(
                                "Relevance Score",
                                f"{dataset.get('relevance_score', 0):.2f}%"
                            )

                            st.write(
                                dataset.get("description", "")
                            )

                            st.write(
                                dataset.get("reason", "")
                            )

                            url = dataset.get("url", "")

                            if url.startswith("https://"):

                                st.link_button(
                                    "View Dataset",
                                    url
                                )

                else:

                    st.info(
                        "No relevant datasets were found."
                    )

            st.caption(
                "External datasets are recommendations only. "
                "They are not automatically merged with "
                "the original dataset."
            )



# ==========================================
# EXPORT RESULTS
# ==========================================


elif page == "Export Results":

    st.title("📥 Export Results")

    st.caption(
        "Download your datasets, correction history "
        "and analysis reports."
    )

    if "original_df" not in st.session_state:

        st.warning(
            "Please upload a dataset on the Home page."
        )

    else:

        df = st.session_state["original_df"]

        cleaning_result = st.session_state.get(
            "cleaning_result"
        )

        ml_result = st.session_state.get(
            "ml_result"
        )

        detection_result = st.session_state.get(
            "detection_result"
        )

        # Original dataset

        st.subheader("1. Original Dataset")

        with st.container(border=True):

            c1, c2 = st.columns(2)

            c1.metric("Rows", len(df))
            c2.metric("Columns", len(df.columns))

            st.caption(
                "The original dataset remains unchanged."
            )

            st.download_button(
                "Download Original Dataset",
                data=df.to_csv(index=False),
                file_name="original_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )

        # Cleaned dataset

        st.subheader("2. Cleaned Dataset")

        if cleaning_result is not None:

            cleaned_df = cleaning_result["cleaned_df"]

            with st.container(border=True):

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Original Rows",
                    len(df)
                )

                c2.metric(
                    "Cleaned Rows",
                    len(cleaned_df)
                )

                c3.metric(
                    "Quality Score",
                    f"{cleaning_result['quality_after']:.2f}%"
                )

                st.download_button(
                    "Download Cleaned Dataset",
                    data=cleaned_df.to_csv(index=False),
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        else:

            st.info(
                "Complete Smart Cleaning to download "
                "the cleaned dataset."
            )

        # Correction report

        st.subheader("3. Correction History")

        if cleaning_result is not None:

            corrections = cleaning_result.get(
                "corrections", []
            )

            if corrections:

                correction_df = pd.DataFrame(corrections)

                st.dataframe(
                    correction_df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Correction Report",
                    data=correction_df.to_csv(index=False),
                    file_name="correction_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.info("No corrections recorded.")

        else:

            st.info("Cleaning results are not available.")

        # Uncertain errors

        st.subheader("4. Manual Review Report")

        if cleaning_result is not None:

            uncertain = cleaning_result.get(
                "uncertain_errors", []
            )

            if uncertain:

                review_df = pd.DataFrame(uncertain)

                st.dataframe(
                    review_df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Manual Review Report",
                    data=review_df.to_csv(index=False),
                    file_name="manual_review.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.success(
                    "No uncertain errors reported."
                )

        else:

            st.info("Complete Smart Cleaning first.")

        # Error detection report

        st.subheader("5. Error Detection Report")

        if detection_result is not None:

            errors = detection_result.get("errors", [])

            if errors:

                error_df = pd.DataFrame(errors)

                st.dataframe(
                    error_df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Error Detection Report",
                    data=error_df.to_csv(index=False),
                    file_name="error_detection_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.info("No detailed errors reported.")

        else:

            st.info(
                "Run Advanced Detection from "
                "the Data Quality page."
            )

        # ML performance report

        st.subheader("6. ML Performance Report")

        if ml_result is not None:

            ml_config = st.session_state.get(
                "ml_config", (None, None, None)
            )

            report = pd.DataFrame([{

                "Target Column": ml_config[0],

                "Algorithm": ml_config[1],

                "Baseline Validation Accuracy (%)":
                    format_percentage(
                        ml_result.get("baseline_accuracy")
                    ),

                "Best Validation Accuracy (%)":
                    format_percentage(
                        ml_result.get("best_accuracy")
                    ),

                "Baseline Macro F1 (%)":
                    format_percentage(
                        ml_result.get("baseline_f1")
                    ),

                "Best Macro F1 (%)":
                    format_percentage(
                        ml_result.get("best_f1")
                    ),

                "Final Test Accuracy (%)":
                    format_percentage(
                        ml_result.get("test_accuracy")
                    ),

                "Final Test F1 (%)":
                    format_percentage(
                        ml_result.get("test_f1")
                    ),

                "Desired Accuracy (%)":
                    format_percentage(
                        ml_result.get("target_accuracy")
                    ),

                "Best Strategy":
                    ml_result.get("best_strategy"),

                "Target Achieved":
                    ml_result.get("target_achieved"),

                "Limitations":
                    "; ".join(
                        map(
                            str,
                            ml_result.get("limitations", [])
                        )
                    )

            }])

            st.dataframe(
                report.T,
                use_container_width=True
            )

            st.download_button(
                "Download ML Performance Report",
                data=report.to_csv(index=False),
                file_name="ml_performance_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            strategies = ml_result.get(
                "strategy_results", []
            )

            if strategies:

                strategy_df = pd.DataFrame(strategies)

                st.download_button(
                    "Download Strategy Comparison",
                    data=strategy_df.to_csv(index=False),
                    file_name="strategy_comparison.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        else:

            st.info(
                "Complete ML Optimization to "
                "generate the performance report."
            )

        st.divider()

        st.caption(
            "DataRevive AI | Original data preservation "
            "and transparent correction tracking"
        )

