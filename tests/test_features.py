import pandas as pd

from src.features import build_preprocessor

NUMERIC = ["age", "hours_per_week"]
CATEGORICAL = ["workclass"]


def make_df(workclasses):
    return pd.DataFrame(
        {"age": [25, 40, 60][: len(workclasses)], "hours_per_week": [40, 50, 20][: len(workclasses)],
         "workclass": workclasses}
    )


def test_output_has_one_column_per_numeric_and_category():
    pre = build_preprocessor(NUMERIC, CATEGORICAL)
    out = pre.fit_transform(make_df(["Private", "State-gov", "Private"]))
    assert out.shape == (3, len(NUMERIC) + 2)


def test_unseen_category_does_not_raise():
    pre = build_preprocessor(NUMERIC, CATEGORICAL)
    pre.fit(make_df(["Private", "State-gov", "Private"]))
    out = pre.transform(make_df(["Never-seen"]))
    assert out.shape == (1, len(NUMERIC) + 2)
