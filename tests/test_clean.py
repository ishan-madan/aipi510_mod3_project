from io import StringIO

from src.data.clean import COLUMNS, clean, parse_raw

TRAIN_SAMPLE = """\
39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K
50, Self-emp-not-inc, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial, Husband, White, Male, 0, 0, 13, United-States, >50K
54, ?, 180211, Some-college, 10, Married-civ-spouse, ?, Husband, Asian-Pac-Islander, Male, 0, 0, 60, South, >50K
39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K
"""

TEST_SAMPLE = """\
|1x3 Cross validator
25, Private, 226802, 11th, 7, Never-married, Machine-op-inspct, Own-child, Black, Male, 0, 0, 40, United-States, <=50K.
44, Private, 160323, Some-college, 10, Married-civ-spouse, Machine-op-inspct, Husband, Black, Male, 7688, 0, 40, United-States, >50K.
"""

DROP = ["fnlwgt", "education"]


def test_parse_raw_reads_all_columns():
    df = parse_raw(StringIO(TRAIN_SAMPLE))
    assert list(df.columns) == COLUMNS
    assert len(df) == 4
    assert df.loc[0, "workclass"] == "State-gov"


def test_parse_raw_skips_test_header_line():
    df = parse_raw(StringIO(TEST_SAMPLE), skip_first_line=True)
    assert len(df) == 2
    assert df.loc[0, "age"] == 25


def test_clean_drops_missing_duplicates_and_columns():
    df = clean(parse_raw(StringIO(TRAIN_SAMPLE)), DROP, "income")
    assert len(df) == 2  # one row has "?" values, one is a duplicate
    assert not set(DROP) & set(df.columns)
    assert df.isna().sum().sum() == 0


def test_clean_maps_target_including_trailing_period():
    df = clean(parse_raw(StringIO(TEST_SAMPLE), skip_first_line=True), DROP, "income")
    assert df["income"].tolist() == [0, 1]
    assert df["income"].dtype == int
