import hashlib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from ml_engine import train_model, validate_model, initialize_result, inspect_quality, display_labels


def _navigate(page):
    st.session_state["navigation_request"] = page
    if page == "Smart Cleaning":
        st.session_state["ml_requested_clean_target"] = (st.session_state.get("ml_selection") or {}).get("target")


def _automatic_class_mapping(df, target):
    # Prefix numeric class codes without guessing their semantic meaning.
    import re
    return {str(label): (f'Class {label}' if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', str(label)) else str(label))
            for label in df[target].dropna().unique()}


def render_ml_page():
    # The host page supplies the redesigned ML title.
    st.caption('Classification only | Evaluate, improve, then confirm on unseen data.')
    if not isinstance(st.session_state.get('original_df'), pd.DataFrame) or st.session_state['original_df'].empty:
        st.warning('Upload a dataset on Home first.')
        return
    df=st.session_state['original_df']
    active = st.session_state.get('current_df')
    if not isinstance(active, pd.DataFrame):
        active = df
    if st.session_state.get('active_version', 0):
        st.info('Quality checks use the active cleaned dataset. Training and independent evaluation use the original upload with train-only preprocessing to avoid leakage.')
    saved=st.session_state.get('ml_selection', {})
    columns=list(df.columns)
    algorithms=['random_forest','decision_tree','logistic_regression','naive_bayes']
    target=st.selectbox('Target column (what to predict)',columns,index=columns.index(saved['target']) if saved.get('target') in columns else None)
    algorithm=st.selectbox('Algorithm',algorithms,index=algorithms.index(saved.get('algorithm','random_forest')),format_func=lambda x:x.replace('_',' ').title())
    mode=st.radio('Accuracy goal',['Default (90%)','Custom'],index=int(saved.get('mode')=='Custom'),horizontal=True)
    goal=90 if mode.startswith('Default') else st.slider('Desired accuracy (%)',50,100,saved.get('goal',90))
    evaluation_mode=st.radio('Evaluation dataset',['Automatic split','External labelled CSV'],index=int(saved.get('evaluation_mode')=='External labelled CSV'),horizontal=True)
    st.session_state['ml_selection']={'target':target,'algorithm':algorithm,'mode':mode,'goal':goal,'evaluation_mode':evaluation_mode}
    config=(target,algorithm,goal,evaluation_mode,hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest(),tuple(df.columns),st.session_state.get("ml_cleaning_strategy"), st.session_state.get('active_version', 0))
    if st.session_state.get('ml_config') != config:
        for key in ('ml_result','recommendation_result','ml_trained','ml_validation_hash'):
            st.session_state.pop(key,None)
        st.session_state['ml_config']=config
    if target is None:
        st.info('Select the actual class label, not an ID or continuous measurement.')
        return
    st.subheader('1. Data quality check')
    quality = inspect_quality(active, target)
    st.dataframe(pd.DataFrame([{'Check': k, 'Count': v, 'Status': 'Review' if v else 'Clear'} for k,v in quality.items()]), hide_index=True, use_container_width=True)
    if any(quality.values()):
        st.warning('Review detected issues before training. Potential outliers and imbalance are not necessarily errors.')
        st.button('Go to Smart Cleaning', on_click=_navigate, args=('Smart Cleaning',), key='ml_clean_pre')
        st.caption('Return here after Smart Cleaning to evaluate using train-only preprocessing.')
    strategy = st.session_state.get('ml_cleaning_strategy')
    if strategy in ('mean','median','knn'):
        st.info(f'Smart Cleaning selected {strategy}. The selected preprocessing will be fitted on training data only.')
    mapping = _automatic_class_mapping(df, target)
    st.write(f'Labelled rows: {df[target].count()} | Classes: {df[target].nunique()}')
    dataset_id = hashlib.sha256(pd.util.hash_pandas_object(df,index=False).sort_values().values.tobytes()).hexdigest()
    finalized = st.session_state.get('ml_finalized_datasets', set())
    if dataset_id in finalized:
        st.warning('An independent test has already been evaluated for this dataset in this session. Use genuinely fresh data for another cycle.')
    if st.button('1. Train model',type='primary',disabled=dataset_id in finalized):
        for key in ('ml_result','ml_trained','recommendation_result','ml_validation_hash'):
            st.session_state.pop(key,None)
        try:
            with st.spinner('Training model...'):
                st.session_state['ml_trained']=train_model(df,target,algorithm,goal/100,st.session_state.get('ai_context'),external=evaluation_mode=='External labelled CSV',cleaning_strategy=strategy)
        except Exception as exc:
            st.error(str(exc))
            if any(x in str(exc).lower() for x in ('insufficient','least populated')):
                r=initialize_result(goal/100); r.update(status='insufficient',error=str(exc),recommend_external_data=True)
                st.session_state['ml_result']=r
                st.warning('Insufficient dataset. Open Dataset Recommendations.')
                st.button('Find alternative datasets', on_click=_navigate, args=('Dataset Recommendations',), key='ml_recommend_train')
    state=st.session_state.get('ml_trained')
    if state is None: return
    st.success('Model trained successfully. Validation is now available.')
    st.metric('Training accuracy',f"{state['training_accuracy']:.2%}")
    st.caption(f"Training time: {state['training_seconds']:.3f} seconds")
    external=None; external_hash='automatic'
    if state['external']:
        uploaded=st.file_uploader('2. Upload independent validation CSV',type=['csv'],key='ml_external_csv')
        if uploaded is None:
            st.session_state.pop('ml_result',None); return
        try:
            external=pd.read_csv(uploaded); external_hash=hashlib.sha256(uploaded.getvalue()).hexdigest()
        except Exception as exc:
            st.error(str(exc)); return
    if st.session_state.get('ml_validation_hash') != external_hash:
        st.session_state.pop('ml_result',None); st.session_state.pop('recommendation_result',None)
        st.session_state['ml_validation_hash']=external_hash
    def run():
        try:
            with st.spinner('Validating fitted model...'):
                r=validate_model(state,external)
            st.session_state['ml_result']=r
            st.session_state.pop('recommendation_result',None)
        except Exception as exc:
            st.session_state.pop('ml_result',None); st.error(str(exc))
    if st.session_state.get('ml_result') is None and st.button('2. Validate trained model',type='primary'):
        run()
    r=st.session_state.get('ml_result')
    if not r or 'status' not in r:
        return
    if r['error']:
        st.error(r['error'])
        if r['recommend_external_data']:
            st.info('Insufficient labelled data. Open Dataset Recommendations to find alternatives.')
        return
    status=r['status']
    messages={'satisfied':'Validation goal met. Confirm on the independent test set.', 'needs_optimization':'Recoverable data issues detected. Review Smart Cleaning.', 'insufficient':'Limited labelled samples or non-informative features. Consider additional data.', 'review':'Review target, features and algorithm; low accuracy alone does not prove insufficient data.'}
    (st.success if status=='satisfied' else st.warning)(messages[status])
    st.subheader({'satisfied':'Accepted (validation)','needs_optimization':'Needs more cleaning','insufficient':'Insufficient dataset (provisional)','review':'Needs further investigation'}[status])
    st.write('Split sizes:',r['split_sizes'])
    st.metric('Training accuracy',f"{r['training_accuracy']:.2%}")
    st.metric('Majority-class validation baseline',f"{r['majority_accuracy']:.2%}")
    m=r['reports']['validation']
    definitions={'accuracy':'Fraction of correct predictions','macro_f1':'Equal-weight average F1 across classes','precision':'Equal-weight average class precision','recall':'Equal-weight average class recall','balanced_accuracy':'Average recall across classes'}
    st.subheader('Validation performance')
    cols=st.columns(3)
    cols[0].metric('Correct predictions',f"{m['correct_predictions']} / {m['total_predictions']}")
    cols[1].metric('Incorrect predictions',m['incorrect_predictions'])
    cols[2].metric('Total predictions',m['total_predictions'])
    st.progress(m['accuracy'])
    st.caption(f"Evaluation time: {r['validation_seconds']:.3f} seconds")
    with st.expander('Actual vs predicted labels'):
        predictions = m['predictions'].copy()
        for col in ('actual','predicted'):
            predictions[col] = predictions[col].map(lambda v: mapping.get(str(v),str(v)))
        st.dataframe(predictions,use_container_width=True)
        st.download_button('Download predictions CSV',predictions.to_csv(index=False),'validation_predictions.csv','text/csv')
    st.dataframe(pd.DataFrame([{'Metric':k.replace('_',' ').title(),'Score':f'{m[k]:.2%}','Meaning':v} for k,v in definitions.items()]),hide_index=True,use_container_width=True)
    st.metric('Accuracy goal',f'{goal}% ',f"{(m['accuracy']-goal/100)*100:+.2f} pp vs goal")
    names = display_labels(m['labels'], mapping)
    rename = dict(zip(m['labels'], names))
    st.write('Predicted class counts:', {rename.get(k,k):v for k,v in m['predicted_counts'].items()})
    st.subheader('Confusion matrix (rows actual, columns predicted)')
    matrix = pd.DataFrame(m['confusion_matrix'], index=names, columns=names)
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=names, y=names,
        text=matrix.values, texttemplate='%{text}',
        colorscale='Blues',
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Records: %{z}<extra></extra>'
    ))
    fig.update_xaxes(title='Predicted class', type='category', side='bottom')
    fig.update_yaxes(title='Actual class', type='category', autorange='reversed')
    fig.update_layout(height=max(420, min(1000, 35 * len(names) + 180)), margin=dict(l=30,r=30,t=25,b=40))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander('Confusion matrix table'):
        st.dataframe(matrix, use_container_width=True)
    st.subheader('Class-wise performance')
    st.dataframe(pd.DataFrame(m['class_report']).T.rename(index=rename),use_container_width=True)
    goal_missed = m['accuracy'] < goal/100
    for item in r['limitations']:
        st.write('• '+item)
    if r['recommend_external_data']:
        st.info('Open Dataset Recommendations in the sidebar to search for relevant datasets.')
    if goal_missed and not r['recommend_external_data']:
        st.warning('Accuracy goal not achieved. Review data quality in Smart Cleaning; low accuracy alone does not prove cleaning is needed.')
        st.button('Go to Smart Cleaning', on_click=_navigate, args=('Smart Cleaning',), key='ml_clean_validation')
    if r['recommend_external_data']:
        st.button('Find alternative datasets', on_click=_navigate, args=('Dataset Recommendations',), key='ml_recommend')
    if status == 'satisfied' and r['test_accuracy'] is None and st.button('Finalize and evaluate unseen test data'):
        if dataset_id in finalized:
            st.warning('This dataset has already been finalized in this session. Use fresh data.')
            return
        test=r['_finalize']()
        r.update(test_accuracy=test['accuracy'],test_f1=test['macro_f1'],target_achieved=test['accuracy']>=goal/100)
        r['reports']['test']=test
        r.pop('_finalize',None)
        st.session_state['ml_finalized_datasets'] = finalized | {dataset_id}
        st.rerun()
    if r['test_accuracy'] is not None:
        st.subheader('Final independent test results')
        st.dataframe(pd.DataFrame([{'Metric':k,'Score':f"{r['reports']['test'][k]:.2%}"} for k in definitions]),hide_index=True)
        (st.success if r['target_achieved'] else st.warning)('Test accuracy goal achieved.' if r['target_achieved'] else 'Test accuracy goal not achieved. Do not tune against this test set.')
        if not r['target_achieved']:
            st.warning('Review cleaning, feature relevance, class balance and overfitting. A failed test alone does not prove poor data quality. Use a fresh independent test for any new optimization cycle.')
            st.button('Review Smart Cleaning', on_click=_navigate, args=('Smart Cleaning',), key='ml_clean_test')
