"""Read any table and find out what is in it (MLOps stage: data, EDA).

EDA means exploratory data analysis: looking at the data before training.
"""

import csv
import io

import numpy as np
import pandas as pd

MAX_CATEGORIES = 50


class DataError(ValueError):
    """A problem with the data that the user can fix."""


def read_table(file_name, raw, min_rows=30):
    """Turn an uploaded CSV or Excel file into a clean table."""
    try:
        if file_name.lower().endswith(".xlsx"):
            data = pd.read_excel(io.BytesIO(raw))
        else:
            data = read_csv(raw)
    except DataError:
        raise
    except Exception as error:  # pandas raises many different errors for bad files
        raise DataError(
            f"Cannot read {file_name}. Save it as CSV or .xlsx and try again."
        ) from error
    return clean_table(data, min_rows)


def read_csv(raw):
    """Read CSV text and detect the separator (comma, semicolon, tab or |)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # common for files saved by Excel
    if not text.strip():
        raise DataError("The file is empty.")
    try:
        separator = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t|").delimiter
    except csv.Error:
        separator = ","
    return pd.read_csv(io.StringIO(text), sep=separator, low_memory=False)


def clean_table(data, min_rows=30):
    """Fix common file problems. Real cleaning decisions are left to the user."""
    data = data.dropna(axis="index", how="all").dropna(axis="columns", how="all")
    data = data.reset_index(drop=True)
    data.columns = [str(name).strip() for name in data.columns]
    # Excel and pandas often save the row number as a column without a name.
    data = data[[name for name in data.columns if not name.startswith("Unnamed:")]].copy()
    if data.columns.duplicated().any():
        raise DataError("Two columns have the same name. Rename one of them.")
    if len(data) < min_rows or (min_rows > 1 and data.shape[1] < 2):
        raise DataError(f"The table needs at least 2 columns and {min_rows} rows.")
    for name in data.columns:
        data[name] = clean_column(data[name])
    return data


def clean_column(column):
    """Convert text such as "1,200" to numbers, and true/false to words."""
    if pd.api.types.is_bool_dtype(column):
        return column.map({True: "Yes", False: "No"})
    if pd.api.types.is_numeric_dtype(column):
        return column.replace([np.inf, -np.inf], np.nan)
    if pd.api.types.is_datetime64_any_dtype(column):
        return column
    text = column.map(lambda value: str(value).strip(), na_action="ignore")
    numbers = pd.to_numeric(text.str.replace(",", ""), errors="coerce")
    # Accept a few bad cells, such as "n/a" or "?", which become missing values.
    if numbers.notna().sum() >= 0.95 * column.notna().sum():
        return numbers.astype(float)
    return text.replace("", np.nan)


def column_role(column):
    """Decide how to use a column. Returns the role and, if ignored, the reason."""
    unique = column.nunique()
    if unique <= 1:
        return "ignore", "only one value"
    if pd.api.types.is_datetime64_any_dtype(column):
        return "ignore", "date"
    if pd.api.types.is_numeric_dtype(column):
        return ("ignore", "row identifier") if is_identifier(column) else ("number", "")
    if unique > MAX_CATEGORIES or unique > len(column) / 2:
        return "ignore", "too many different text values"
    return "category", ""


def is_identifier(column):
    """Row numbers and IDs carry no information about the target."""
    if column.isna().any() or column.nunique() < len(column):
        return False
    name = str(column.name).lower()
    looks_like_id = name == "id" or name.endswith(("_id", " id"))
    return looks_like_id or bool((column.diff().iloc[1:] == 1).all())


def columns_by_role(data, role):
    """List the columns with one role: number, category or ignore."""
    return [name for name in data.columns if column_role(data[name])[0] == role]


def describe_columns(data):
    """Summarise every column in one table."""
    rows = []
    for name in data.columns:
        column, (role, reason) = data[name], column_role(data[name])
        is_number = role == "number"
        rows.append(
            {
                "column": name,
                "role": f"ignored: {reason}" if role == "ignore" else role,
                "missing": int(column.isna().sum()),
                "missing %": round(100 * column.isna().mean(), 1),
                "different values": int(column.nunique()),
                "min": float(column.min()) if is_number else None,
                "mean": round(float(column.mean()), 3) if is_number else None,
                "max": float(column.max()) if is_number else None,
                "example": str(column.dropna().iloc[0]) if column.notna().any() else "",
            }
        )
    return pd.DataFrame(rows)


def count_outliers(column):
    """Count values far outside the middle half of the data (the 1.5 x IQR rule)."""
    low, high = column.quantile([0.25, 0.75])
    margin = 1.5 * (high - low)
    return int(((column < low - margin) | (column > high + margin)).sum())


def quality_notes(data, target=None):
    """List possible problems and what to do about each one."""
    notes = []
    duplicates = int(data.duplicated().sum())
    if duplicates:
        notes.append(f"**{duplicates} duplicate rows.** Remove them if they are copying mistakes.")
    for name in data.columns:
        missing = data[name].isna().mean()
        if missing > 0.4:
            notes.append(f"**{name}** is {missing:.0%} empty. Consider leaving it out.")
        elif missing > 0:
            notes.append(
                f"**{name}** has {data[name].isna().sum()} missing values. "
                "Training fills them automatically."
            )
        role, reason = column_role(data[name])
        if role == "ignore":
            notes.append(f"**{name}** is not used: {reason}.")
    for name in columns_by_role(data, "number"):
        outliers = count_outliers(data[name])
        if outliers > 0.05 * len(data):
            notes.append(
                f"**{name}** has {outliers} unusually low or high values. "
                "Check whether they are real."
            )
    return notes + target_notes(data, target)


def target_notes(data, target):
    """Check for uneven classes and for features that give the answer away."""
    if target is None:
        return []
    notes = []
    if column_role(data[target])[0] == "category":
        share = data[target].value_counts(normalize=True)
        if share.iloc[-1] < 0.5 / len(share):
            notes.append(
                f"**Uneven classes:** only {share.iloc[-1]:.0%} of rows are "
                f"'{share.index[-1]}'. Look at F1, not only accuracy."
            )
    else:
        numbers = data[columns_by_role(data, "number")]
        if target in numbers:
            strength = numbers.corr()[target].drop(target).abs()
            for name in strength[strength > 0.98].index:
                notes.append(
                    f"**{name}** is almost the same as the target. Will you know it "
                    "before predicting? If not, leave it out (this is data leakage)."
                )
    return notes
