import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from ml_engine import optimize_dataset, prepare_dataset, split_dataset, calculate_metrics

KEYS = set('baseline_accuracy baseline_f1 best_accuracy best_f1 precision recall test_accuracy test_f1 target_accuracy target_achieved best_strategy strategy_results limitations recommend_external_data error'.split())

@pytest.fixture(scope='module')
def data():
    df = load_breast_cancer(as_frame=True).frame.copy()
    df.loc[df.index[:50], 'mean radius'] = np.nan
    return df

@pytest.fixture(scope='module', params=['random_forest','decision_tree','logistic_regression'])
def evaluated(data, request):
    return optimize_dataset(data, 'target', request.param)

def test_contract(evaluated):
    assert set(evaluated) == KEYS
    assert evaluated['error'] is None

def test_metrics(evaluated):
    for key in ('baseline_accuracy','baseline_f1','best_accuracy','best_f1','precision','recall','test_accuracy','test_f1'):
        assert 0 <= evaluated[key] <= 1

def test_strategies(evaluated):
    rows = evaluated['strategy_results']
    assert {r['strategy'] for r in rows} == {'mean','median','knn'}
    best = max(rows, key=lambda r: (r['accuracy'],r['macro_f1']))
    assert evaluated['best_strategy'] == best['strategy']
    assert evaluated['best_accuracy'] == best['accuracy']

def test_default_target(evaluated):
    assert evaluated['target_accuracy'] == .9
    assert evaluated['target_achieved'] == (evaluated['test_accuracy'] >= .9)

def test_custom_target(data):
    r = optimize_dataset(data,'target','decision_tree',.95)
    assert r['error'] is None
    assert r['target_accuracy'] == .95
    assert r['target_achieved'] == (r['test_accuracy'] >= .95)

def test_original_preserved(data):
    original = data.copy(deep=True)
    optimize_dataset(data,'target','decision_tree')
    pd.testing.assert_frame_equal(data, original)

def test_duplicates_and_splits(data):
    X,y = prepare_dataset(pd.concat([data,data],ignore_index=True),'target')
    assert len(X) == len(data)
    a,b,c,ya,yb,yc = split_dataset(X,y)
    assert len(a)+len(b)+len(c) == len(X)
    assert not set(a.index)&set(b.index)
    assert not set(a.index)&set(c.index)
    assert not set(b.index)&set(c.index)
    assert set(ya)==set(yb)==set(yc)==set(y)

def test_insufficient(data):
    r = optimize_dataset(data.head(10),'target','random_forest')
    assert r['error'] and r['recommend_external_data'] and not r['target_achieved']

@pytest.mark.parametrize('threshold',[0,-.1,1.1,float('nan')])
def test_invalid_threshold(data,threshold):
    assert optimize_dataset(data,'target','random_forest',threshold)['error']

def test_invalid_algorithm(data):
    assert optimize_dataset(data,'target','invalid')['error']

def test_missing_target(data):
    assert optimize_dataset(data,'absent','random_forest')['error']

def test_continuous_target(data):
    df=data.copy(); df['target']=np.arange(len(df))+.5
    assert optimize_dataset(df,'target','random_forest')['error']

def test_limitations():
    rng=np.random.default_rng(42)
    df=pd.DataFrame({'feature_1':rng.normal(size=80),'feature_2':rng.normal(size=80),'constant_feature':1,'target':[0]*64+[1]*16})
    df.loc[rng.choice(df.index,40,replace=False),'feature_1']=np.nan
    r=optimize_dataset(df,'target','random_forest',1.0)
    assert r['error'] is None
    assert not r['target_achieved']
    assert r['recommend_external_data']
    for term in ('imbalance','missing','constant'):
        assert term in ' '.join(r['limitations']).lower()

def test_categorical():
    rng=np.random.default_rng(12)
    df=pd.DataFrame({'category':['a','b']*60,'number':rng.normal(size=120),'target':[0,1]*60})
    df.loc[::7,'category']=None
    r=optimize_dataset(df,'target','logistic_regression')
    assert r['error'] is None
    assert len(r['strategy_results'])==3

def test_perfect_metrics():
    assert all(v==1 for v in calculate_metrics([0,1,0,1],[0,1,0,1]).values())
