import sys
from unittest.mock import Mock
import pandas as pd
import pytest
import privacy as p


@pytest.mark.parametrize("v", ["sample@example.org", "1234 5678 9012", "ABCDE1234F",
                               "9000000000", "3ZZ24CD001"])
def test_neutral_header(v):
    df = pd.DataFrame({"x": [None, v], "age": [20, 23]})
    assert p.detect_sensitive_columns(df) == ["x"]


def test_mask():
    df = pd.DataFrame({"fullName":["Example",None], "Account_Number":[1,2],
                       "USN":["abc","xyz"], "extra":[2,3]},index=[6,9])
    before = df.copy()
    found = p.detect_sensitive_columns(df)
    assert found == ["fullName", "Account_Number", "USN"]
    preview = p.mask_sensitive_data(df, found + ["extra"])
    assert set(preview.loc[6]) == {"[MASKED]"}
    assert pd.isna(preview.at[9,"fullName"])
    pd.testing.assert_frame_equal(df, before)
    with pytest.raises(ValueError):
        p.mask_sensitive_data(df, ["missing"])


def test_safe_report():
    record = dict(column="phone", row_id="private", value="private", reason="private")
    assert p.mask_report([record], ["phone"]) == [dict(item=1,column="[MASKED]",status="flagged")]


@pytest.mark.parametrize("mode,flag", [(True,"1"),(None,"1"),("False","1"),(False,"0")])
def test_closed(monkeypatch,mode,flag):
    monkeypatch.setenv("DATAREVIVE_EXTERNAL",flag)
    external=Mock()
    monkeypatch.setitem(sys.modules,"ai_recommendation",external)
    df=pd.DataFrame({"Crop":["a","b"],"Rainfall":[1,2]})
    result=p.get_dataset_context(df,private_mode=mode,approved_metadata={"rows":2})
    assert result["domain"]=="Agriculture"
    assert not p.get_recommendations({"rows":2},[],private_mode=mode)["recommendations"]
    assert not external.mock_calls
    assert not p.get_privacy_status(mode,[])["external_access_allowed"]


def test_standard(monkeypatch):
    monkeypatch.setenv("DATAREVIVE_EXTERNAL","1")
    external=Mock()
    monkeypatch.setitem(sys.modules,"ai_recommendation",external)
    df=pd.DataFrame({"age":[20]})
    p.get_dataset_context(df,private_mode=False)
    assert not external.mock_calls
    p.get_dataset_context(df,private_mode=False,approved_metadata={"rows":1})
    external.understand_dataset.assert_called_once_with({"rows":1})
    p.get_recommendations({"rows":1},[],private_mode=False)
    external.recommend_datasets.assert_called_once_with({"rows":1},[])


def test_context():
    df=pd.DataFrame({"USN":["a","b"],"CGPA":[8,9],"Pass":[0,1]})
    ctx=p.infer_dataset_context(df,"Pass")
    assert ctx["domain"]=="Education" and ctx["possible_task"]=="Binary classification"
    assert set(ctx)==set("domain purpose attributes possible_task logical_rules error".split())
    assert p.infer_dataset_context(pd.DataFrame())["domain"]=="Unknown"
