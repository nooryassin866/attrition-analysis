import pandas as pd


def attrition_rate(df: pd.DataFrame) -> float:
    # An empty table has no attrition to report; avoid dividing by zero.
    if len(df) == 0:
        return 0.0
    leavers = df[df["attrition"] == "Yes"]
    return round((len(leavers) / len(df)) * 100, 2)


def attrition_by_department(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("department").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("attrition_rate", ascending=False).reset_index()


def attrition_by_overtime(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("overtime").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.reset_index()


def average_income_by_attrition(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("attrition")["monthly_income"]
        .mean()
        .round(2)
        .reset_index(name="avg_monthly_income")
    )


def satisfaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("job_satisfaction").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    # Rate = share of employees at this satisfaction level who left.
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("job_satisfaction").reset_index()
