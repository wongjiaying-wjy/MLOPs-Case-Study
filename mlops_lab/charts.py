"""All charts, in one style (MLOps stage: EDA, web app).

Every function returns a Plotly figure. Plotly charts are interactive: point at
a mark to see its values, drag to zoom, double-click to reset.
"""

import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK = "#c4c4c4", "#191919"
# At most three colours: more are hard to tell apart, above all for colour-blind readers.
CATEGORY_COLOURS = (BLUE, ORANGE, AQUA)
LIGHT_TO_BLUE = [[0, "#eef5fe"], [1, "#84b9f3"]]
FULL_BLUE = [[0, "#cce3fd"], [1, "#0e3d7e"]]
# Pale ends keep the dark numbers readable.
RED_TO_BLUE = [[0, "#f28b8b"], [0.5, "#f4f4f4"], [1, "#84b9f3"]]
MAX_POINTS = 2000


def tidy(figure, title="", x="", y="", height=380, legend=False):
    """Give every chart the same quiet look."""
    figure.update_layout(
        title=title,
        xaxis_title=x,
        yaxis_title=y,
        height=height,
        showlegend=legend,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        plot_bgcolor="white",
        font_color=INK,
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="#ececec", zeroline=False)
    return figure


def thin_out(data):
    """Draw a random sample, because thousands of points hide each other."""
    return data.sample(MAX_POINTS, random_state=0) if len(data) > MAX_POINTS else data


# ---------- EDA ----------


def histogram(column, bins=30):
    """Show how the values of one numeric column are spread."""
    low, high = float(column.min()), float(column.max())
    size = (high - low) / bins or 1
    figure = go.Figure(
        go.Histogram(
            x=column,
            xbins={"start": low, "end": high + size, "size": size},
            marker_color=BLUE,
            hovertemplate="%{x}<br>%{y} rows<extra></extra>",
        )
    )
    mean, median = column.mean(), column.median()
    # Put the two labels on opposite sides, so they do not overlap.
    mean_side, median_side = ("right", "left") if mean >= median else ("left", "right")
    figure.add_vline(
        x=mean,
        line_color=INK,
        line_width=2,
        annotation_text=f"mean {mean:,.4g}",
        annotation_position=f"top {mean_side}",
    )
    figure.add_vline(
        x=median,
        line_color=INK,
        line_width=2,
        line_dash="dot",
        annotation_text=f"median {median:,.4g}",
        annotation_position=f"top {median_side}",
    )
    figure.update_layout(bargap=0.05)
    return tidy(figure, f"Distribution of {column.name}", str(column.name), "Rows")


def category_bars(column, top=15):
    """Count the rows in each category."""
    counts = column.fillna("(missing)").astype(str).value_counts().head(top)[::-1]
    figure = go.Figure(
        go.Bar(
            x=counts,
            y=counts.index,
            orientation="h",
            marker_color=BLUE,
            text=counts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x} rows<extra></extra>",
        )
    )
    figure.update_yaxes(type="category")
    return tidy(
        figure,
        f"Rows per value of {column.name}",
        "Rows",
        "",
        height=max(260, 32 * len(counts) + 110),
    )


def box_by_group(data, number, group, top=12):
    """Compare a numeric column between groups."""
    order = data.groupby(group)[number].median().sort_values(ascending=False)
    common = data[group].value_counts().head(top).index
    figure = go.Figure()
    for name in [name for name in order.index if name in common]:
        figure.add_box(
            y=data.loc[data[group] == name, number],
            name=str(name),
            marker_color=BLUE,
            line_width=2,
            boxpoints="outliers",
            marker_size=4,
        )
    figure.update_xaxes(type="category")
    return tidy(figure, f"{number} for each {group}", str(group), str(number))


def scatter(data, x, y, colour=None):
    """Show how two numeric columns move together, optionally coloured by a third."""
    data = thin_out(data)
    figure = go.Figure()
    hover = f"{x} %{{x}}<br>{y} %{{y}}"
    dot = {"size": 8, "line": {"color": "white", "width": 1}}
    if colour is None:
        figure.add_scattergl(
            x=data[x],
            y=data[y],
            mode="markers",
            marker={**dot, "color": BLUE},
            hovertemplate=hover + "<extra></extra>",
        )
    elif pd.api.types.is_numeric_dtype(data[colour]):
        # The 2% limits stop a few extreme values from using up the whole colour scale.
        low, high = data[colour].quantile([0.02, 0.98])
        figure.add_scattergl(
            x=data[x],
            y=data[y],
            mode="markers",
            text=data[colour],
            marker={
                **dot,
                "color": data[colour],
                "colorscale": FULL_BLUE,
                "cmin": low,
                "cmax": high,
                "colorbar": {"title": str(colour)},
            },
            hovertemplate=hover + f"<br>{colour} %{{text}}<extra></extra>",
        )
    else:
        for name, rows, shade in split_colours(data, colour):
            figure.add_scattergl(
                x=rows[x],
                y=rows[y],
                mode="markers",
                name=name,
                marker={**dot, "color": shade},
                hovertemplate=hover + f"<br>{name}<extra></extra>",
            )
    is_category = colour is not None and not pd.api.types.is_numeric_dtype(data[colour])
    return tidy(figure, f"{y} against {x}", str(x), str(y), height=440, legend=is_category)


def split_colours(data, column):
    """Give the three most common categories a colour. The rest become grey."""
    names = list(data[column].value_counts().index)
    main = names[:3]
    groups = []
    if len(names) > 3 or data[column].isna().any():
        groups.append(("Other", data[~data[column].isin(main)], GREY))
    colours = zip(main, CATEGORY_COLOURS, strict=False)
    return groups + [(str(name), data[data[column] == name], shade) for name, shade in colours]


def category_grid(data, x, y, top=12):
    """Count the rows for each pair of categories."""
    rows = data[
        data[x].isin(data[x].value_counts().head(top).index)
        & data[y].isin(data[y].value_counts().head(top).index)
    ]
    table = pd.crosstab(rows[y], rows[x])
    return heat(table, f"Rows for each {x} and {y}", x, y, LIGHT_TO_BLUE, "%{z} rows")


def heat(table, title, x, y, colours, value_text, limit=None, digits=0):
    """Draw a table as coloured cells with the number written in each."""
    figure = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=[str(name) for name in table.columns],
            y=[str(name) for name in table.index],
            colorscale=colours,
            xgap=2,
            ygap=2,
            zmin=-limit if limit else None,
            zmax=limit,
            showscale=False,
            text=table.round(digits).to_numpy(),
            # Numbers do not fit in a wide table. Point at a cell to see its value.
            texttemplate=f"%{{text:.{digits}f}}" if table.shape[1] <= 10 else "",
            textfont_color=INK,
            hovertemplate=f"%{{y}} / %{{x}}<br>{value_text}<extra></extra>",
        )
    )
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category", autorange="reversed")
    return tidy(figure, title, x, y, height=max(320, 34 * len(table) + 140))


def correlation(data):
    """Show how strongly each pair of numeric columns moves together."""
    return heat(
        data.corr(),
        "Correlation (-1 to 1)",
        "",
        "",
        RED_TO_BLUE,
        "correlation %{z:.2f}",
        limit=1,
        digits=2,
    )


def missing_bars(data):
    """Show which columns have gaps."""
    share = (data.isna().mean() * 100).round(1)
    share = share[share > 0].sort_values()
    figure = go.Figure(
        go.Bar(
            x=share,
            y=share.index,
            orientation="h",
            marker_color=BLUE,
            text=share,
            texttemplate="%{text}%",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x}% missing<extra></extra>",
        )
    )
    return tidy(figure, "Missing values", "% of rows", "", height=max(220, 32 * len(share) + 110))


# ---------- Results ----------


def compare_models(candidates, metric, selected):
    """Compare one metric between models. The selected model is blue."""
    names = list(candidates)[::-1]
    values = [candidates[name][metric] for name in names]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            text=values,
            texttemplate="%{text:.3f}",
            marker_color=[BLUE if name == selected else GREY for name in names],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x}<extra></extra>",
        )
    )
    return tidy(
        figure, f"{metric} (blue = selected model)", metric, "", height=44 * len(names) + 130
    )


def actual_against_predicted(actual, predicted, name):
    """A perfect model puts every point on the diagonal line."""
    rows = thin_out(pd.DataFrame({"actual": actual, "predicted": predicted}))
    ends = [float(rows.min().min()), float(rows.max().max())]
    figure = go.Figure(
        go.Scattergl(
            x=rows["actual"],
            y=rows["predicted"],
            mode="markers",
            marker={"color": BLUE, "size": 8, "line": {"color": "white", "width": 1}},
            customdata=rows["predicted"] - rows["actual"],
            hovertemplate="Actual %{x:.4g}<br>Predicted %{y:.4g}<br>Error %{customdata:.4g}"
            "<extra></extra>",
        )
    )
    figure.add_scatter(
        x=ends,
        y=ends,
        mode="lines",
        hoverinfo="skip",
        line={"color": INK, "width": 2, "dash": "dot"},
    )
    return tidy(
        figure, f"{name}: actual against predicted (test data)", "Actual", "Predicted", height=440
    )


def confusion(matrix, classes, title="Confusion matrix (test data)"):
    """Show correct predictions (on the diagonal) and mistakes (elsewhere)."""
    table = pd.DataFrame(matrix, index=classes, columns=classes)
    return heat(table, title, "Predicted", "Actual", LIGHT_TO_BLUE, "%{z} cases")


def importance_bars(importance, top=12):
    """Show which features the model depends on most."""
    values = importance.tail(top)
    figure = go.Figure(
        go.Bar(
            x=values,
            y=values.index,
            orientation="h",
            marker_color=BLUE,
            hovertemplate="%{y}<br>score drop %{x:.4g}<extra></extra>",
        )
    )
    return tidy(
        figure,
        "Which features matter most?",
        "Drop in score when shuffled",
        "",
        height=max(260, 30 * len(values) + 120),
    )


def what_if(values, outputs, current, feature, output_name, limits):
    """Show how the prediction changes when only one input changes.

    The limits are the usual range of the output. Without them, the axis would
    zoom in and make tiny effects look large.
    """
    if isinstance(current, str):
        figure = go.Figure(
            go.Bar(
                x=values,
                y=outputs,
                marker_color=[BLUE if v == current else GREY for v in values],
                hovertemplate="%{x}<br>%{y:.4g}<extra></extra>",
            )
        )
        figure.update_xaxes(type="category")
    else:
        figure = go.Figure(
            go.Scatter(
                x=values,
                y=outputs,
                mode="lines",
                line={"color": BLUE, "width": 2},
                hovertemplate=f"{feature} %{{x:.4g}}<br>%{{y:.4g}}<extra></extra>",
            )
        )
        figure.add_vline(
            x=current,
            line_color=INK,
            line_width=2,
            line_dash="dot",
            annotation_text="current value",
        )
        figure.update_layout(hovermode="x")
    low, high = min(limits[0], min(outputs)), max(limits[1], max(outputs))
    margin = 0.05 * (high - low)
    figure.update_yaxes(range=[low - margin, high + margin])
    return tidy(figure, f"What if only {feature} changes?", str(feature), output_name)


# ---------- Clustering ----------


def search_line(search, column, title, k):
    """Draw one score against k and mark the chosen k."""
    figure = go.Figure(
        go.Scatter(
            x=search["k"],
            y=search[column],
            mode="lines+markers",
            marker_size=8,
            line={"color": BLUE, "width": 2},
            hovertemplate="k = %{x}<br>%{y}<extra></extra>",
        )
    )
    figure.add_vline(x=k, line_dash="dot", line_color=INK, annotation_text=f" k = {k}")
    return tidy(figure, title, "Number of clusters (k)", "", height=300)


def cluster_scatter(data, labels, x, y, highlight, new_point=None):
    """Highlight one cluster, name them all and mark a new row with a star."""
    data = thin_out(data.assign(_cluster=labels))
    figure = go.Figure()
    for inside, shade in ((False, GREY), (True, BLUE)):
        rows = data[(data["_cluster"] == highlight) == inside]
        figure.add_scattergl(
            x=rows[x],
            y=rows[y],
            mode="markers",
            customdata=rows["_cluster"],
            marker={"color": shade, "size": 8, "line": {"color": "white", "width": 1}},
            hovertemplate=f"Cluster %{{customdata}}<br>{x} %{{x}}<br>{y} %{{y}}<extra></extra>",
        )
    for number, centre in data.groupby("_cluster")[[x, y]].mean().iterrows():
        if new_point and number == highlight:
            continue  # The title names this cluster, and a label could hide the star
        figure.add_annotation(
            x=centre[x],
            y=centre[y],
            text=f"<b>Cluster {number}</b>",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.85)",
        )
    if new_point:
        # Text is drawn above the points, so the star is never hidden.
        figure.add_annotation(
            x=new_point[x],
            y=new_point[y],
            text="★",
            showarrow=False,
            font={"size": 30, "color": ORANGE},
            hovertext=f"New row<br>{x} {new_point[x]:g}<br>{y} {new_point[y]:g}",
        )
    title = f"Blue = cluster {highlight}" + (", star = new row" if new_point else "")
    return tidy(figure, title, str(x), str(y), height=460)


def cluster_profile(clusters):
    """Compare each cluster with the average row, feature by feature."""
    table = pd.DataFrame(
        {f"Cluster {cluster['cluster']}": cluster["difference"] for cluster in clusters}
    )
    return heat(
        table,
        "Difference from the average (in standard deviations)",
        "",
        "",
        RED_TO_BLUE,
        "%{z:.2f}",
        limit=2,
        digits=1,
    )
