"""Tests for the cleaning rules, the data dictionary export and the realism check."""

import json

import pandas as pd
import pytest

from data_preprocess import check_realism, clean_profiles, export_data_dictionary


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(clean_profiles.RAW_CSV)


def test_kaggle_file_is_already_clean(raw):
    assert set(clean_profiles.count_problems(raw).values()) == {0}
    pd.testing.assert_frame_equal(clean_profiles.clean(raw), raw)


def test_added_errors_are_all_found_and_fixed(raw):
    dirty, added = clean_profiles.add_known_errors(raw)
    assert clean_profiles.count_problems(dirty) == added
    cleaned = clean_profiles.clean(dirty)
    left = clean_profiles.count_problems(cleaned)
    assert left.pop("missing_feature") == added["missing_feature"] + added["invalid_values"]
    assert set(left.values()) == {0}
    assert len(cleaned) == len(raw) + 50 - 25 - 30 - 40


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("country", " DEUTSCHLAND", "Germany"),
        ("gender", "f", "Female"),
        ("country", "Italy", None),
        ("age", 17, None),
        ("age", 40.5, None),
        ("credit_score", 851, None),
        ("balance", -0.01, None),
        ("products_number", 0, None),
        ("active_member", 2, None),
        ("estimated_salary", "unknown", None),
    ],
)
def test_single_value_rules(raw, column, value, expected):
    frame = raw.head(3).astype("object")
    frame.loc[1, column] = value
    result = clean_profiles.clean(frame).loc[1, column]
    assert pd.isna(result) if expected is None else result == expected


def test_outliers_are_kept(raw):
    assert clean_profiles.clean(raw)["age"].max() == 92


def test_dictionary_documents_every_column():
    tables = export_data_dictionary.load_tables()
    assert len(tables) == 5
    for name, documented in tables.items():
        file = export_data_dictionary.ROOT / export_data_dictionary.TABLES[name][0]
        assert documented["Column"].tolist() == pd.read_csv(file, nrows=1).columns.tolist()
        assert documented.map(lambda cell: bool(str(cell).strip())).all().all()


def test_dictionary_files_are_up_to_date():
    tables = export_data_dictionary.load_tables()
    parameters = export_data_dictionary.load_parameters()
    text = export_data_dictionary.to_markdown(tables, parameters)
    assert export_data_dictionary.MD_PATH.read_text(encoding="utf-8") == text
    assert "amount_eur_cents` | integer | EUR cents | 100 to 500000" in text


def test_generated_data_matches_its_configuration():
    config = json.loads((check_realism.GENERATED / "run_metadata.json").read_text())["config"]
    transactions = pd.read_csv(check_realism.GENERATED / "transactions.csv")
    batches = pd.read_csv(check_realism.GENERATED / "monitoring_batches.csv")
    checks = check_realism.configured_vs_simulated(transactions, batches, config)
    assert len(checks) == 8
    assert checks["within_expected"].all()
