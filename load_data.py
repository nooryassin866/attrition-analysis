import pandas as pd

REQUIRED_COLUMNS = [
    "employee_id",
    "department",
    "age",
    "monthly_income",
    "job_satisfaction",
    "overtime",
    "travel_frequency",
    "years_at_company",
    "attrition",
]


def load_employee_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_employee_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cleaned = df.copy()
    cleaned["department"] = cleaned["department"].fillna("Unknown").str.strip()
    # Title-case so "yes", "YES" and "Yes" land in the same group.
    # (Department is not title-cased, because that would turn "IT" into "It" and "HR" into "Hr".)
    cleaned["overtime"] = cleaned["overtime"].fillna("No").str.strip().str.title()
    cleaned["travel_frequency"] = cleaned["travel_frequency"].fillna("Rarely").str.strip().str.title()

    # Attrition must be a clear Yes or No. Blank or unrecognised values would
    # otherwise be counted as "stayed" and quietly lower the attrition rate.
    attrition_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    cleaned["attrition"] = cleaned["attrition"].astype("string").str.strip().str.lower().map(attrition_map)
    bad_rows = cleaned[cleaned["attrition"].isna()]
    if not bad_rows.empty:
        raise ValueError(
            f"Attrition must be Yes or No. Check employee_id(s): {bad_rows['employee_id'].tolist()}"
        )
    cleaned["job_satisfaction"] = cleaned["job_satisfaction"].fillna(3)
    cleaned["monthly_income"] = cleaned["monthly_income"].fillna(cleaned["monthly_income"].median())
    return cleaned
