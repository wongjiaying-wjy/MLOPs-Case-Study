"""Interactive data explorer, used by every project (MLOps stage: EDA)."""

import streamlit as st

from mlops_lab import charts
from mlops_lab.profiling import columns_by_role, describe_columns, quality_notes

VIEWS = ["Overview", "One column", "Two columns", "Correlation", "Data quality"]
QUESTIONS = {
    "Overview": "How big is the table, and what is in each column?",
    "One column": "What is typical? Is the shape even, or are there extreme values?",
    "Two columns": "Do two columns move together? Do the groups differ?",
    "Correlation": "Which columns carry the same information? Which follow the target?",
    "Data quality": "What should be fixed before training?",
}


@st.fragment  # Only this part of the page reruns when a control changes
def show_eda(data, key, target=None):
    """Let the user look at the data from five sides."""
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key=f"{key}_view") or VIEWS[0]
    st.caption(f"Ask yourself: {QUESTIONS[view]}")
    numbers, categories = columns_by_role(data, "number"), columns_by_role(data, "category")
    if view == "Data quality":
        show_quality(data, target)
        return
    data = filter_rows(data, numbers, categories, key)
    if len(data) < 2:
        st.info("The filter leaves too few rows. Make it wider.")
    elif view == "Overview":
        show_overview(data)
    elif view == "One column":
        show_one(data, numbers, categories, target, key)
    elif view == "Two columns":
        show_two(data, numbers, categories, target, key)
    else:
        show_correlation(data, numbers, target, key)


def filter_rows(data, numbers, categories, key):
    """Keep only some rows. This affects the charts here, not training."""
    with st.expander("Filter rows"):
        name = st.selectbox("Filter by", ["No filter", *numbers, *categories], key=f"{key}_filter")
        if name in categories:
            choices = sorted(data[name].dropna().unique())
            chosen = st.multiselect("Keep", choices, default=choices, key=f"{key}_keep_{name}")
            data = data[data[name].isin(chosen)]
        elif name in numbers:
            low, high = float(data[name].min()), float(data[name].max())
            limits = st.slider(
                "Keep values between", low, high, (low, high), key=f"{key}_range_{name}"
            )
            data = data[data[name].between(*limits)]
        st.caption(f"{len(data):,} rows shown")
    return data


def show_overview(data):
    """Show the size, the first rows and a summary of every column."""
    cells = st.columns(4)
    cells[0].metric("Rows", f"{len(data):,}")
    cells[1].metric("Columns", data.shape[1])
    cells[2].metric("Missing values", f"{int(data.isna().sum().sum()):,}")
    cells[3].metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    st.dataframe(data.head(200), hide_index=True, height=250)
    st.write("**Columns**")
    st.dataframe(describe_columns(data), hide_index=True)


def show_one(data, numbers, categories, target, key):
    """Draw the distribution of one column."""
    names = numbers + categories
    first = names.index(target) if target in names else 0
    left, right = st.columns(2)
    name = left.selectbox("Column", names, index=first, key=f"{key}_one")
    column = data[name].dropna()
    if name in categories:
        st.plotly_chart(charts.category_bars(data[name]))
        return
    bins = right.slider("Number of bars", 5, 80, 30, key=f"{key}_bins")
    if st.toggle("Hide the most extreme 1% on each side", key=f"{key}_trim"):
        column = column[column.between(*column.quantile([0.01, 0.99]))]
    st.plotly_chart(charts.histogram(column, bins))
    skew = column.skew()
    if abs(skew) > 1:
        side = "high" if skew > 0 else "low"
        st.caption(
            f"The shape is uneven, with a long tail of {side} values. "
            "The median describes a typical row better than the mean."
        )


def show_two(data, numbers, categories, target, key):
    """Pick the right chart for the two chosen columns."""
    names = numbers + categories
    features = [name for name in names if name != target]
    x_default = strongest_feature(data, numbers, target) or features[0]
    y_default = target if target in names else next(n for n in names if n != x_default)
    cells = st.columns(3)
    x = cells[0].selectbox("Horizontal (x)", names, names.index(x_default), key=f"{key}_x")
    y = cells[1].selectbox("Vertical (y)", names, names.index(y_default), key=f"{key}_y")
    if x == y:
        st.info("Choose two different columns.")
    elif x in numbers and y in numbers:
        colour = cells[2].selectbox("Colour by", ["None", *names], key=f"{key}_colour")
        st.plotly_chart(charts.scatter(data, x, y, None if colour == "None" else colour))
        st.caption(
            f"Correlation: {data[x].corr(data[y]):.2f}. "
            "Correlation does not prove that one causes the other."
        )
    elif x in categories and y in categories:
        st.plotly_chart(charts.category_grid(data, x, y))
    else:
        number, group = (x, y) if x in numbers else (y, x)
        st.plotly_chart(charts.box_by_group(data, number, group))
        st.caption("The box holds the middle half of the rows. The line inside is the median.")


def strongest_feature(data, numbers, target):
    """Start with the most interesting pair: the feature closest to the target."""
    if target not in numbers or len(numbers) < 2:
        return numbers[0] if numbers and numbers[0] != target else None
    strength = data[numbers].corr()[target].drop(target).abs()
    return strength.idxmax() if strength.notna().any() else None


def show_correlation(data, numbers, target, key):
    """Draw the correlation table for the chosen columns."""
    if len(numbers) < 2:
        st.info("Correlation needs at least two numeric columns.")
        return
    first = sorted(numbers, key=lambda name: name != target)[:12]
    chosen = st.multiselect("Columns", numbers, default=first, key=f"{key}_corr")
    if len(chosen) < 2:
        st.info("Choose at least two columns.")
        return
    st.plotly_chart(charts.correlation(data[chosen]))
    st.caption(
        "Blue: both rise together. Red: one rises while the other falls. "
        "Grey: no straight-line relation."
    )


def show_quality(data, target):
    """List the problems found and draw the gaps."""
    notes = quality_notes(data, target)
    if not notes:
        st.success("No common problems found.")
        return
    for note in notes:
        st.markdown(f"- {note}")
    if data.isna().any().any():
        st.plotly_chart(charts.missing_bars(data))
