"""Unit tests for src/metrics.py.

Each test uses a tiny, hand-made table so the expected answer can be
worked out on paper. The comments show that working.
"""

import pandas as pd
import pytest

from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def small_team():
    """Eight employees with an easy-to-check mix of leavers.

    Sales:   4 people, 3 left  -> 75%
    HR:      2 people, 1 left  -> 50%
    Finance: 2 people, 0 left  ->  0%
    Overall: 8 people, 4 left  -> 50%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "Finance", "Finance"],
            "overtime": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No"],
            "job_satisfaction": [1, 1, 2, 4, 2, 3, 4, 4],
            "monthly_income": [3000, 4000, 5000, 9000, 4000, 6000, 7000, 8000],
            "attrition": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_returns_expected_percent(small_team):
    # 4 leavers out of 8 employees
    assert attrition_rate(small_team) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 leaver out of 3 = 33.333...% -> 33.33
    df = pd.DataFrame({"attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_when_nobody_leaves():
    df = pd.DataFrame({"attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_when_everybody_leaves():
    df = pd.DataFrame({"attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_empty_table_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_returns_expected_columns(small_team):
    result = attrition_by_department(small_team)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(small_team):
    result = attrition_by_department(small_team)
    expected = pd.DataFrame(
        {
            "department": ["Sales", "HR", "Finance"],
            "employees": [4, 2, 2],
            "leavers": [3, 1, 0],
            "attrition_rate": [75.0, 50.0, 0.0],
        }
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_attrition_by_department_sorted_highest_rate_first(small_team):
    rates = attrition_by_department(small_team)["attrition_rate"].tolist()
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_values(small_team):
    # Overtime Yes: ids 1,2,3,5 -> 4 people, 4 left -> 100%
    # Overtime No:  ids 4,6,7,8 -> 4 people, 0 left ->   0%
    result = attrition_by_overtime(small_team)
    expected = pd.DataFrame(
        {
            "overtime": ["No", "Yes"],
            "employees": [4, 4],
            "leavers": [0, 4],
            "attrition_rate": [0.0, 100.0],
        }
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_values(small_team):
    # Leavers: 3000, 4000, 5000, 4000 -> 16000 / 4 = 4000.00
    # Stayers: 9000, 6000, 7000, 8000 -> 30000 / 4 = 7500.00
    result = average_income_by_attrition(small_team)
    expected = pd.DataFrame(
        {"attrition": ["No", "Yes"], "avg_monthly_income": [7500.0, 4000.0]}
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_average_income_rounds_to_two_decimals():
    # 1000 + 1000 + 1001 = 3001 / 3 = 1000.333... -> 1000.33
    df = pd.DataFrame({"attrition": ["Yes", "Yes", "Yes"], "monthly_income": [1000, 1000, 1001]})
    assert average_income_by_attrition(df)["avg_monthly_income"].iloc[0] == 1000.33


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_values(small_team):
    # Level 1: ids 1,2     -> 2 people, 2 left -> 100%
    # Level 2: ids 3,5     -> 2 people, 2 left -> 100%
    # Level 3: id 6        -> 1 person, 0 left ->   0%
    # Level 4: ids 4,7,8   -> 3 people, 0 left ->   0%
    result = satisfaction_summary(small_team)
    expected = pd.DataFrame(
        {
            "job_satisfaction": [1, 2, 3, 4],
            "employees": [2, 2, 1, 3],
            "leavers": [2, 2, 0, 0],
            "attrition_rate": [100.0, 100.0, 0.0, 0.0],
        }
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_satisfaction_rate_is_share_of_group_not_share_of_all_leavers():
    # Guards the earlier bug, where the rate was leavers / ALL leavers.
    # Level 1: 2 of 2 left -> 100% (old bug would show 2/3 = 66.67%)
    # Level 4: 1 of 4 left ->  25% (old bug would show 1/3 = 33.33%)
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[4, "attrition_rate"] == 25.0


def test_satisfaction_summary_with_no_leavers_gives_zero_not_blank():
    df = pd.DataFrame({"job_satisfaction": [3, 4], "attrition": ["No", "No"]})
    result = satisfaction_summary(df)
    assert result["attrition_rate"].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# Consistency across metrics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "metric", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_group_tables_add_up_to_company_totals(small_team, metric):
    # Every employee and every leaver should appear in exactly one group.
    result = metric(small_team)
    assert result["employees"].sum() == len(small_team)
    assert result["leavers"].sum() == (small_team["attrition"] == "Yes").sum()


@pytest.mark.parametrize(
    "metric", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_group_rates_are_between_0_and_100(small_team, metric):
    rates = metric(small_team)["attrition_rate"]
    assert rates.between(0, 100).all()


# Each group metric and the column it groups by.
GROUP_METRICS = [
    (attrition_by_department, "department"),
    (attrition_by_overtime, "overtime"),
    (satisfaction_summary, "job_satisfaction"),
]


@pytest.mark.parametrize("metric, group_column", GROUP_METRICS)
def test_group_counts_include_rows_with_blank_employee_id(metric, group_column):
    # A missing ID is still a person: group "A" has 2 people, both left.
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3],
            group_column: ["A", "A", "B"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    result = metric(df).set_index(group_column)
    assert result.loc["A", "employees"] == 2
    assert result.loc["A", "attrition_rate"] == 100.0


@pytest.mark.parametrize("metric, group_column", GROUP_METRICS)
def test_group_rates_round_to_two_decimals(metric, group_column):
    # 1 leaver out of 3 = 33.333...% -> 33.33
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            group_column: ["A", "A", "A"],
            "attrition": ["Yes", "No", "No"],
        }
    )
    assert metric(df)["attrition_rate"].tolist() == [33.33]


@pytest.mark.parametrize(
    "metric",
    [attrition_rate, attrition_by_department, attrition_by_overtime,
     average_income_by_attrition, satisfaction_summary],
)
def test_metrics_do_not_change_the_input_table(small_team, metric):
    before = small_team.copy()
    metric(small_team)
    pd.testing.assert_frame_equal(small_team, before)
