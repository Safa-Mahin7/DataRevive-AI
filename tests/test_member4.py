import pytest
import ai_recommendation as m

meta = dict(columns=["churn", "phone", "age", "api_key", "email"], rows=5,
            column_count=5, purpose="Customer churn", target_column="churn",
            dtypes={"age":"int64"}, raw_data=["private row"])

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("DATAREVIVE_EXTERNAL","1")
    monkeypatch.setenv("GEMINI_API_KEY","fake")
    monkeypatch.setattr(m,"_search",lambda q: [])
    monkeypatch.setattr(m,"_gemini",lambda *args: {})

def test_off(monkeypatch):
    monkeypatch.setenv("DATAREVIVE_EXTERNAL","0")
    info = m.understand_dataset(meta)
    assert info["domain"] == "Unknown" and info["error"]
    assert m.recommend_datasets(meta, [])["recommendations"] == []

def test_privacy():
    data=m._metadata(meta)
    assert data["columns"] == ["churn","age"]
    assert "private row" not in str(data)

def test_structure(monkeypatch):
    def mock(task, data, fields):
        assert "private row" not in str(data)
        return dict(domain="Telecom",purpose="Customer churn",possible_task="Classification",logical_rules=[])
    monkeypatch.setattr(m,"_gemini",mock)
    info=m.understand_dataset(meta)
    assert set(info)==set("domain purpose attributes possible_task logical_rules error".split())
    assert info["domain"]=="Telecom" and info["error"] is None

def test_failure(monkeypatch):
    def fail(*args):
        raise RuntimeError("sensitive failure")
    monkeypatch.setattr(m,"_gemini",fail)
    monkeypatch.setattr(m,"_search",fail)
    for result in [m.understand_dataset(meta),m.recommend_datasets(meta,[])]:
        assert result["error"] and "sensitive" not in result["error"]

def test_rank(monkeypatch):
    rows=[dict(ref=f"owner/item-{i}",name="Churn",description="Customer" if i==1 else "Telecom") for i in range(5)]
    rows += [rows[1],dict(ref="../fake",name="Customer churn")]
    monkeypatch.setattr(m,"_search",lambda q: rows)
    r=m.recommend_datasets(meta,["samples"])["recommendations"]
    assert len({a["url"] for a in r})==3
    assert r[0]["url"]=="https://www.kaggle.com/datasets/owner/item-1"
    assert all(0<a["relevance_score"]<=100 for a in r)
    assert set(r[0])==set("name source url description relevance_score reason".split())

def test_no_relevant_results():
    assert m._rank(m._metadata(meta),["churn"],[dict(ref="a/b",name="flowers")])==[]

def test_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert m._queries(m._metadata(meta),[])==["Customer churn"]
    assert m.understand_dataset(meta)["error"]
