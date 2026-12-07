"""End-to-end check of the real BrightPath dataset.

The expected numbers below were worked out independently (counting rows in
data/employees.csv by hand, without pandas or the project code). If one of
these tests fails, either the data file changed or a metric is now wrong.
"""

from pathlib import Path

import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture(scope="module")
def employees():
    return clean_employee_data(load_employee_data(DATA_FILE))


def test_dataset_has_30_employees_with_unique_ids(employees):
    assert len(employees) == 30
    assert employees["employee_id"].is_unique


def test_overall_attrition_rate(employees):
    # 13 leavers / 30 employees
    assert attrition_rate(employees) == 43.33


def test_attrition_by_department(employees):
    result = attrition_by_department(employees).set_index("department")
    expected = {
        "Sales": (5, 3, 60.0),
        "Support": (5, 3, 60.0),
        "Operations": (5, 2, 40.0),
        "HR": (5, 2, 40.0),
        "IT": (5, 2, 40.0),
        "Finance": (5, 1, 20.0),
    }
    assert set(result.index) == set(expected)
    for dept, (people, leavers, rate) in expected.items():
        assert result.loc[dept, "employees"] == people
        assert result.loc[dept, "leavers"] == leavers
        assert result.loc[dept, "attrition_rate"] == rate


def test_attrition_by_overtime(employees):
    result = attrition_by_overtime(employees).set_index("overtime")
    assert result.loc["Yes", ["employees", "leavers", "attrition_rate"]].tolist() == [13, 13, 100.0]
    assert result.loc["No", ["employees", "leavers", "attrition_rate"]].tolist() == [17, 0, 0.0]


def test_average_income_by_attrition(employees):
    # Leavers: 57,400 / 13 = 4,415.38   Stayers: 107,300 / 17 = 6,311.76
    result = average_income_by_attrition(employees).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4415.38
    assert result.loc["No", "avg_monthly_income"] == 6311.76


def test_satisfaction_summary(employees):
    result = satisfaction_summary(employees).set_index("job_satisfaction")
    expected = {1: (2, 2, 100.0), 2: (11, 11, 100.0), 3: (9, 0, 0.0), 4: (8, 0, 0.0)}
    for level, (people, leavers, rate) in expected.items():
        assert result.loc[level, "employees"] == people
        assert result.loc[level, "leavers"] == leavers
        assert result.loc[level, "attrition_rate"] == rate
