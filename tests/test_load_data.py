"""Tests for src/load_data.py (data cleaning rules)."""

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data


def make_employee(**overrides):
    """One valid raw employee row; pass keyword args to change any field."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "Yes",
        "travel_frequency": "Rarely",
        "years_at_company": 2,
        "attrition": "Yes",
    }
    row.update(overrides)
    return row


def test_valid_data_passes_through_unchanged():
    df = pd.DataFrame([make_employee(), make_employee(employee_id=2, attrition="No")])
    cleaned = clean_employee_data(df)
    pd.testing.assert_frame_equal(cleaned, df, check_dtype=False)


def test_cleaning_does_not_modify_the_original_table():
    df = pd.DataFrame([make_employee(overtime=" yes ")])
    clean_employee_data(df)
    assert df.loc[0, "overtime"] == " yes "


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_missing_required_column_raises_error(column):
    df = pd.DataFrame([make_employee()]).drop(columns=[column])
    with pytest.raises(ValueError, match=column):
        clean_employee_data(df)


# --- attrition -------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [("Yes", "Yes"), ("yes", "Yes"), (" YES ", "Yes"), ("Y", "Yes"),
     ("No", "No"), ("no", "No"), ("N", "No")],
)
def test_attrition_spellings_are_standardised(raw, expected):
    df = pd.DataFrame([make_employee(attrition=raw)])
    assert clean_employee_data(df).loc[0, "attrition"] == expected


@pytest.mark.parametrize("bad_value", [None, "", "Maybe", "1"])
def test_blank_or_unclear_attrition_raises_error_naming_the_employee(bad_value):
    df = pd.DataFrame([make_employee(), make_employee(employee_id=2002, attrition=bad_value)])
    with pytest.raises(ValueError, match="2002"):
        clean_employee_data(df)


# --- text columns ----------------------------------------------------------

def test_overtime_and_travel_spellings_are_standardised():
    df = pd.DataFrame(
        [
            make_employee(overtime="yes", travel_frequency="frequent"),
            make_employee(employee_id=2, overtime=" YES ", travel_frequency="Frequent "),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned["overtime"].tolist() == ["Yes", "Yes"]
    assert cleaned["travel_frequency"].tolist() == ["Frequent", "Frequent"]


def test_department_acronyms_keep_their_capitals():
    df = pd.DataFrame([make_employee(department=" IT "), make_employee(employee_id=2, department="HR")])
    assert clean_employee_data(df)["department"].tolist() == ["IT", "HR"]


# --- filling blanks --------------------------------------------------------

def test_blank_values_are_filled_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_employee(monthly_income=4000),
            make_employee(employee_id=2, monthly_income=5000),
            make_employee(employee_id=4, monthly_income=9000),
            make_employee(
                employee_id=3,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
        ]
    )
    row = clean_employee_data(df).iloc[3]
    assert row["department"] == "Unknown"
    assert row["overtime"] == "No"
    assert row["travel_frequency"] == "Rarely"
    assert row["job_satisfaction"] == 3
    # Median of 4000, 5000, 9000 is 5000 (the mean would be 6000).
    assert row["monthly_income"] == 5000
