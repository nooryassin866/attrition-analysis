import pandas as pd
import pytest
from src.load_data import clean_employee_data
from src.metrics import attrition_rate, attrition_by_department, satisfaction_summary


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_rate_empty_table_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


def test_satisfaction_rate_is_share_of_each_group_who_left():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0  # 2 of 2 left
    assert result.loc[4, "attrition_rate"] == 25.0  # 1 of 4 left


def test_group_counts_include_rows_with_blank_employee_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3],
            "department": ["Sales", "Sales", "HR"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    result = attrition_by_department(df).set_index("department")
    assert result.loc["Sales", "employees"] == 2
    assert result.loc["Sales", "attrition_rate"] == 100.0


def _raw_employee(**overrides):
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


def test_cleaning_rejects_blank_attrition():
    df = pd.DataFrame([_raw_employee(), _raw_employee(employee_id=2, attrition=None)])
    with pytest.raises(ValueError, match="2"):
        clean_employee_data(df)


def test_cleaning_standardises_yes_no_spelling():
    df = pd.DataFrame(
        [
            _raw_employee(overtime="yes", attrition="Y"),
            _raw_employee(employee_id=2, overtime="YES ", attrition="no"),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned["overtime"].tolist() == ["Yes", "Yes"]
    assert cleaned["attrition"].tolist() == ["Yes", "No"]
