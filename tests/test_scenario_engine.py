import numpy as np
import pandas as pd
import pytest

from core import scenario_engine as se


def test_formula_builder_is_safe_and_handles_zero_division():
    df = pd.DataFrame({"Unit Price": [10.0, 20.0, 30.0], "Qty": [2, 3, 0]})
    out = se.evaluate_formula(df, "[Unit Price] * [Qty]")
    assert out.tolist()[:2] == [20.0, 60.0]
    ratio = se.evaluate_formula(df, "[Unit Price] / [Qty]")
    assert ratio.iloc[2] != np.inf and pd.isna(ratio.iloc[2])
    for formula in ("__import__('os')", "[Qty].mean()", "[Qty] ** 9"):
        with pytest.raises(ValueError): se.evaluate_formula(df, formula)


def test_scenarios_apply_to_copies_and_compare_kpis():
    df = pd.DataFrame({"sales": [10.0, 20.0, 30.0], "region": ["A", "B", "A"]})
    before = df.copy(deep=True)
    frame, log = se.run(df, [{"type":"percent","column":"sales","value":10,"where":{"col":"region","op":"eq","value":"A"}},
                              {"type":"formula","name":"Margin","expression":"[sales] * 0.2"}])
    assert frame["sales"].tolist() == [11,20,33] and len(log)==2
    pd.testing.assert_frame_equal(df,before)
    table=se.compare(df,{"scenario":frame},["sales","Margin"],"sum")
    assert table.loc[1,"sales"] == 64 and table.loc[1,"Margin"] == 12.8


def test_scenario_rejects_incompatible_or_invalid_operations():
    df=pd.DataFrame({"name":["A","B"],"n":[1,2]})
    with pytest.raises(ValueError,match="numeric"): se.apply_operation(df,{"type":"add","column":"name","value":2})
    with pytest.raises(ValueError,match="does not exist"): se.evaluate_formula(df,"[missing] + 1")
