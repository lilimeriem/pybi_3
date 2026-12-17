import json
import pandas as pd
from core import ask_engine


def test_ask_uses_computed_evidence_and_never_embeds_raw_rows():
    df=pd.DataFrame({"Revenue":[10.0,20.0,30.0],"Cost":[2.0,8.0,9.0],"Region":["North","South","North"]})
    result=ask_engine.analyze(df,"What is the highest Revenue?")
    assert result["evidence"]["value"]==30 and result["evidence"]["matching_rows"]==1
    assert "context" not in result["evidence"]
    assert json.loads(ask_engine.evidence_json(result))["kind"]=="extreme"
    corr=ask_engine.analyze(df,"Show strongest correlation")
    assert corr["evidence"]["method"]=="Pearson" and "causation" in corr["message"]


def test_ask_handles_missing_and_category_frequency():
    df=pd.DataFrame({"Segment":["A","A","B",None],"Value":[1,None,3,4]})
    assert ask_engine.analyze(df,"Where are missing values?")["evidence"]["total_missing"]==2
    assert ask_engine.analyze(df,"Most common Segment")["evidence"]["top_values"][0]["value"]=="A"
