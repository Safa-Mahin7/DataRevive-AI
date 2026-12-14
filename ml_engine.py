import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from cleaning import build_preprocessor

RANDOM_STATE = 42
SUPPORTED_ALGORITHMS = ('random_forest', 'decision_tree', 'logistic_regression')
SUPPORTED_STRATEGIES = ('mean', 'median', 'knn')


def get_model(algorithm):
    if algorithm == 'random_forest':
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    if algorithm == 'decision_tree':
        return DecisionTreeClassifier(random_state=42)
    if algorithm == 'logistic_regression':
        return LogisticRegression(max_iter=2000, random_state=42)
    raise ValueError(f'Unsupported algorithm: {algorithm}')


def prepare_dataset(df, target_column):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError('Invalid or empty dataset')
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names found')
    if target_column not in df.columns:
        raise ValueError('Target column not found')
    data = df.copy(deep=True).dropna(subset=[target_column]).drop_duplicates().reset_index(drop=True)
    X = data.drop(columns=[target_column]).copy()
    y = data[target_column].copy()
    if X.shape[1] == 0:
        raise ValueError('No input features available')
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            X[col] = X[col].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    combined = X.copy()
    combined[target_column] = y
    keep = ~combined.duplicated()
    X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
    if len(X) < 30:
        raise ValueError('Insufficient data: at least 30 unique labelled records required')
    if type_of_target(y) not in ('binary', 'multiclass'):
        raise ValueError('Only classification datasets are supported')
    if y.nunique() < 2:
        raise ValueError('Target must contain at least two classes')
    if y.value_counts().min() < 5:
        raise ValueError('Insufficient labelled samples in one or more classes')
    return X, y


def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=.4, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=.5, random_state=42, stratify=y_temp)
    for labels in (y_train, y_val, y_test):
        if set(labels.unique()) != set(y.unique()):
            raise ValueError('Insufficient class coverage for reliable evaluation')
    return X_train, X_val, X_test, y_train, y_val, y_test


def calculate_metrics(y_true, y_pred):
    return dict(accuracy=float(accuracy_score(y_true,y_pred)), macro_f1=float(f1_score(y_true,y_pred,average='macro',zero_division=0)), precision=float(precision_score(y_true,y_pred,average='macro',zero_division=0)), recall=float(recall_score(y_true,y_pred,average='macro',zero_division=0)))


def _evaluate(preprocessor, X_train, X_val, y_train, y_val, algorithm):
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', get_model(algorithm))])
    pipeline.fit(X_train, y_train)
    return pipeline, calculate_metrics(y_val, pipeline.predict(X_val))


def evaluate_strategy(X_train, X_val, y_train, y_val, algorithm, strategy):
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f'Unsupported cleaning strategy: {strategy}')
    return _evaluate(build_preprocessor(X_train, strategy), X_train, X_val, y_train, y_val, algorithm)


def evaluate_baseline(X_train, X_val, y_train, y_val, algorithm):
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    preprocessor = ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True)), ('scaler', StandardScaler())]), numeric),
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='__MISSING__', keep_empty_features=True)), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])
    return _evaluate(preprocessor, X_train, X_val, y_train, y_val, algorithm)


def initialize_result(target_accuracy=.90):
    return dict(baseline_accuracy=None, baseline_f1=None, best_accuracy=None, best_f1=None, precision=None, recall=None, test_accuracy=None, test_f1=None, target_accuracy=target_accuracy, target_achieved=False, best_strategy='', strategy_results=[], limitations=[], recommend_external_data=False, error=None)


def analyze_dataset_limitations(X, y, X_train, y_train, best_pipeline, best_metrics, context=None):
    limitations = []
    recommend = False
    counts = y.value_counts()
    if len(X) < 100:
        limitations.append(f'Potentially insufficient labelled data: only {len(X)} unique records.')
        recommend = True
    if counts.min() < 20:
        limitations.append(f'Limited class coverage: smallest class has {counts.min()} labelled records.')
        recommend = True
    ratio = counts.max() / counts.min()
    if ratio >= 4:
        limitations.append(f'Class imbalance detected: {ratio:.2f}:1.')
        recommend = True
    for col, ratio in X.isna().mean().items():
        if ratio >= .30:
            limitations.append(f"Feature '{col}' contains {ratio:.2%} missing values.")
            recommend = True
    constant = [str(c) for c in X if X[c].nunique(dropna=True) <= 1]
    if constant:
        limitations.append('Constant or empty features: ' + ', '.join(constant))
    train_accuracy = accuracy_score(y_train, best_pipeline.predict(X_train))
    if train_accuracy - best_metrics['accuracy'] >= .10:
        limitations.append(f"Possible overfitting: training {train_accuracy:.2%}, validation {best_metrics['accuracy']:.2%}.")
    if best_metrics['accuracy'] <= y_train.value_counts(normalize=True).max() + .05:
        limitations.append('Limited improvement over majority-class baseline; investigate feature relevance, labels and model suitability.')
    if isinstance(context, dict) and any(t in str(context.get('possible_task','')).lower() for t in ('regression','clustering')):
        limitations.append('AI context suggests a non-classification task; verify target suitability.')
    if not limitations:
        limitations.append('No major dataset limitation identified by the implemented checks. The target may exceed achievable model performance.')
    return limitations, recommend


def optimize_dataset(df, target_column, algorithm, target_accuracy=.90, context=None):
    result = initialize_result()
    try:
        target_accuracy = float(target_accuracy)
        if not 0 < target_accuracy <= 1:
            raise ValueError('Target accuracy must be greater than 0 and at most 1')
        result['target_accuracy'] = target_accuracy
        if algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError(f'Unsupported algorithm: {algorithm}')
        X, y = prepare_dataset(df, target_column)
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X,y)
        _, baseline = evaluate_baseline(X_train,X_val,y_train,y_val,algorithm)
        result.update(baseline_accuracy=baseline['accuracy'], baseline_f1=baseline['macro_f1'])
        best_pipeline = best_metrics = None
        for strategy in SUPPORTED_STRATEGIES:
            try:
                pipeline, metrics = evaluate_strategy(X_train,X_val,y_train,y_val,algorithm,strategy)
                result['strategy_results'].append(dict(strategy=strategy, accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1']))
                if best_metrics is None or (metrics['accuracy'],metrics['macro_f1']) > (best_metrics['accuracy'],best_metrics['macro_f1']):
                    best_pipeline, best_metrics = pipeline, metrics
                    result['best_strategy'] = strategy
            except Exception as exc:
                result['limitations'].append(f'{strategy} evaluation failed: {exc}')
        if best_pipeline is None:
            raise ValueError('All cleaning strategies failed')
        result.update(best_accuracy=best_metrics['accuracy'], best_f1=best_metrics['macro_f1'], precision=best_metrics['precision'], recall=best_metrics['recall'])
        test = calculate_metrics(y_test,best_pipeline.predict(X_test))
        result.update(test_accuracy=test['accuracy'], test_f1=test['macro_f1'], target_achieved=bool(test['accuracy'] >= target_accuracy))
        if result['best_accuracy'] <= result['baseline_accuracy']:
            result['limitations'].append('Advanced cleaning did not improve validation accuracy over the baseline.')
        if not result['target_achieved']:
            result['limitations'].append(f"Requested accuracy was not achieved. Shortfall: {(target_accuracy-test['accuracy'])*100:.2f} percentage points.")
            limitations, recommend = analyze_dataset_limitations(X,y,X_train,y_train,best_pipeline,best_metrics,context)
            result['limitations'].extend(limitations)
            result['recommend_external_data'] = bool(recommend)
    except Exception as exc:
        result['error'] = str(exc)
        result['target_achieved'] = False
        message = str(exc).lower()
        if any(s in message for s in ('insufficient','least populated class','number of classes','not enough samples')):
            result['limitations'].append(str(exc))
            result['recommend_external_data'] = True
        elif any(s in message for s in ('classification datasets','at least two classes','no input features')):
            result['limitations'].append('Dataset or selected target is unsuitable for supported classification algorithms. Verify the target and dataset purpose.')
    return result
