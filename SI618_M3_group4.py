# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo==0.25.2",
#     "pandas==2.3.3",
#     "numpy==2.5.1",
#     "scikit-learn==1.9.1",
#     "matplotlib==3.11.2",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import matplotlib.pyplot as plt
    import marimo as mo
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score
    from sklearn.model_selection import cross_val_score

    return (
        ConfusionMatrixDisplay,
        KMeans,
        LogisticRegression,
        RandomForestClassifier,
        RocCurveDisplay,
        accuracy_score,
        cross_val_score,
        f1_score,
        mo,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Can month, region and temperature predict the species in a Michigan bee record?

    ## Title and group

    **Group 4** · Ankith, Minhai Li, and Fahad Alobaid.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Response to feedback

    - **Observer effort.** Milestone 2 compared bee records with all insect records to put recording activity in context. Here we predict the species of a submitted record. When and where people look can still shape the patterns the model learns.
    - **Prediction target and zeros.** The teaching team suggested predicting the species of an individual observation because most county-month counts were zero. We took that suggestion and changed the prediction unit from a county-month to one record.
    - **Drafting and AI disclosure.** AI assisted with assembling and checking the notebook, running model comparisons, and drafting explanations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## The prediction task

    We predict the species of **one iNaturalist observation**. The three labels are western honey bee, common eastern bumble bee, and eastern carpenter bee. M2 Q1 compared when the species were recorded. M2 Q2 compared their shares across regions.

    **Features.** We use the observation month and the county's M2 region, both known before identifying the species. A second forest also uses the county's temperature group that day. The daily mean becomes available after the day ends, so this is retrospective identification. The temperature groups are learned from training weather alone.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Data loading and merging

    The models read the saved county-day CSV. Each row has a county, date, region, mean temperature in Celsius, and counts for the three species. We use May–October and counties with at least 20 observations, then expand the counts into individual records.

    We reshaped NOAA's monthly files to daily rows and matched the iNaturalist observations by county and date. We counted each species within each county-day and saved the result with its M2 region. The example below shows one source observation and the value it matched. [NOAA nClimGrid-Daily](https://www.ncei.noaa.gov/products/land-based-station/nclimgrid-daily)
    """)
    return


@app.cell
def _(mo, pd):
    _bees = pd.DataFrame([('Allegan', '2025-05-05', 'Xylocopa virginica')], columns=["county", "observed_on", "species"])
    _monthly = pd.DataFrame([('Allegan', 2025, 5, 9.93)], columns=["county", "year", "month", "day05"])
    _weather_fields = ["county", "year", "month", "day05"]
    print("Bee source example", _bees.shape, _bees.dtypes.astype(str).to_dict())
    print("Weather source example", _monthly.shape, _monthly[_weather_fields].dtypes.astype(str).to_dict())

    # Show one actual observation with its county-day temperature.
    _date = pd.Timestamp("2025-05-05")
    _dates = pd.to_datetime(_bees["observed_on"].str.replace("/", "-", regex=False), format="%Y-%m-%d")
    _observed = _bees.loc[
        _bees["county"].eq("Allegan") & _dates.eq(_date), ["county", "species"]
    ].assign(date=_date)
    _temperature = _monthly.query("county == 'Allegan' and year == 2025 and month == 5")[
        ["county", "day05"]
    ].rename(columns={"day05": "mean_temp_c"}).assign(date=_date)
    _matched = _observed.merge(_temperature, on=["county", "date"], how="left")
    mo.vstack([_bees.head(1), _monthly[_weather_fields].head(1), _matched])
    return


@app.cell(hide_code=True)
def _():
    species_names = ["Honey bee", "Bumble bee", "Carpenter bee"]
    month_names = {5: "May", 6: "June", 7: "July", 8: "August", 9: "September", 10: "October"}
    region_names = ["South", "Middle", "North"]
    return month_names, region_names, species_names


@app.cell(hide_code=True)
def _(mo, month_names, pd):
    _count_columns = {
        "honey_bee_records": "Honey bee",
        "bumble_bee_records": "Bumble bee",
        "carpenter_bee_records": "Carpenter bee",
    }
    _path = mo.notebook_dir() / "M3_county_days.csv"
    _types = {column: "Int64" for column in _count_columns}
    _days = pd.read_csv(_path, dtype=_types | {"mean_temp_c": "float64"})
    _days["county"] = _days["county"].str.strip()
    _days["region"] = _days["region"].str.strip()
    _days["date"] = pd.to_datetime(_days["date"], format="%Y-%m-%d")

    _study = _days.loc[_days["date"].dt.month.isin(month_names)]
    _counts = _study[list(_count_columns)]
    _county_totals = _counts.sum(axis=1).groupby(_study["county"]).sum()
    _eligible = _county_totals[_county_totals >= 20].index
    county_days = _study.loc[_study["county"].isin(_eligible)].sort_values(
        ["county", "date"]
    ).reset_index(drop=True).rename(columns=_count_columns)

    print(f"{len(county_days):,} county-days from {len(_eligible)} eligible counties.")
    print(f"Excluded county-days: {len(_days) - len(county_days):,} outside the season or below the county minimum.")
    return (county_days,)


@app.cell(hide_code=True)
def _(county_days, species_names):
    _counts = county_days.melt(
        id_vars=["county", "region", "date", "mean_temp_c"], value_vars=species_names,
        var_name="species", value_name="record_count",
    )
    _counts["month"] = _counts["date"].dt.month.astype(int)
    _counts["species_order"] = _counts["species"].map(dict(zip(species_names, range(len(species_names)))))
    _counts = _counts.sort_values(["county", "month", "species_order", "date"])

    # A count of n represents n individual records.
    bee_records = _counts.loc[
        _counts.index.repeat(_counts["record_count"].astype(int)),
        ["county", "region", "month", "species", "date", "mean_temp_c"],
    ].reset_index(drop=True)
    return (bee_records,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Training and test split

    Berrien, Calhoun, Emmet, Leelanau, Macomb, and St. Clair stay in the test set. A whole-county split tests how the model works in a place it did not train on. We also keep counties together inside the three training folds. The baseline always guesses the most common training species. Its test score is reported in Evaluation.
    """)
    return


@app.cell(hide_code=True)
def _(bee_records, month_names, pd, region_names):
    _test_names = ["Macomb", "St. Clair", "Berrien", "Calhoun", "Leelanau", "Emmet"]
    _reference_train_order = [
        "Livingston", "Allegan", "Otsego", "Eaton", "Oakland", "Ottawa",
        "Kalamazoo", "Barry", "Washtenaw", "Muskegon", "Kent", "Isabella",
        "Benzie", "Genesee", "Wayne", "Jackson", "Grand Traverse", "Ingham",
    ]
    _county_regions = bee_records[["county", "region"]].drop_duplicates().set_index("county")
    if not set(_test_names + _reference_train_order).issubset(_county_regions.index):
        raise ValueError("Keep the original 24 eligible counties when adding data.")
    _new_train = sorted(set(_county_regions.index) - set(_test_names + _reference_train_order))
    train_counties = _county_regions.loc[_reference_train_order + _new_train].reset_index()
    test_counties = _county_regions.loc[_test_names].reset_index()

    train_rows = bee_records.loc[bee_records["county"].isin(train_counties["county"])].reset_index(drop=True)

    _fold_counties = [set(), set(), set()]
    for _region in region_names:
        _counties = train_counties.loc[train_counties["region"].eq(_region), "county"]
        _shuffled = _counties.sample(frac=1, random_state=618)
        for _index, _county in enumerate(_shuffled):
            _fold_counties[_index % len(_fold_counties)].add(_county)

    cv_splits = []
    for _counties in _fold_counties:
        _validation = train_rows["county"].isin(_counties)
        cv_splits.append((train_rows.index[~_validation], train_rows.index[_validation]))

    def make_features(rows):
        columns = {f"Month · {name}": rows["month"].eq(month) for month, name in month_names.items()}
        columns.update({f"Region · {region}": rows["region"].eq(region) for region in region_names})
        return pd.DataFrame(columns, index=rows.index)

    month_columns = [f"Month · {name}" for name in month_names.values()]
    train_features = make_features(train_rows)
    train_target = train_rows["species"]
    print(f"Training: {len(train_rows):,} records across {len(train_counties)} counties.")
    print(f"Testing: {len(bee_records) - len(train_rows):,} records across {len(test_counties)} counties.")
    return (
        cv_splits,
        make_features,
        month_columns,
        test_counties,
        train_features,
        train_rows,
        train_target,
    )


@app.cell(hide_code=True)
def _(accuracy_score, f1_score, species_names):
    def score_predictions(actual, predicted):
        return {
            "Accuracy": accuracy_score(actual, predicted),
            "Macro F1": f1_score(actual, predicted, average="macro", labels=species_names),
        }

    return (score_predictions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Models

    We compare logistic regression and a 300-tree random forest with month and region. A second forest adds temperature group. The month-only forest helps measure what region adds.

    We tune logistic regularization and forest leaf size by mean macro F1 in the training folds. The output below shows the selected settings and how scores varied across the settings tried.
    """)
    return


@app.cell
def _(
    LogisticRegression,
    RandomForestClassifier,
    cross_val_score,
    cv_splits,
    month_columns,
    train_features,
    train_target,
):
    logistic_name = "Logistic regression (month + region)"
    forest_name = "Random forest (month + region)"
    month_name = "Random forest (month only)"
    leaf_sizes = [20, 5, 1]

    _logistic_models = [LogisticRegression(C=c, max_iter=1000) for c in [0.1, 1.0, 10.0]]
    _logistic_scores = [
        cross_val_score(model, train_features, train_target, cv=cv_splits, scoring="f1_macro").mean()
        for model in _logistic_models
    ]
    _best_logistic = _logistic_models[_logistic_scores.index(max(_logistic_scores))]

    def make_forest(leaf):
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, random_state=618)

    _forests = [make_forest(leaf) for leaf in leaf_sizes]
    _forest_scores = [
        cross_val_score(model, train_features, train_target, cv=cv_splits, scoring="f1_macro").mean()
        for model in _forests
    ]
    _best_forest = _forests[_forest_scores.index(max(_forest_scores))]
    _month_forest = make_forest(_best_forest.min_samples_leaf)
    base_models = {
        logistic_name: _best_logistic.fit(train_features, train_target),
        forest_name: _best_forest.fit(train_features, train_target),
        month_name: _month_forest.fit(train_features[month_columns], train_target),
    }
    base_cv_scores = {logistic_name: max(_logistic_scores), forest_name: max(_forest_scores)}
    baseline_class = train_target.mode().iloc[0]
    print(f"Logistic: C = {_best_logistic.C:g}, validation macro F1 {max(_logistic_scores):.3f} "
          f"(range {min(_logistic_scores):.3f}–{max(_logistic_scores):.3f}).")
    print(f"Forest with month and region: leaf size {_best_forest.min_samples_leaf}, macro F1 "
          f"{max(_forest_scores):.3f} (range {min(_forest_scores):.3f}–{max(_forest_scores):.3f}).")
    return (
        base_cv_scores,
        base_models,
        baseline_class,
        forest_name,
        leaf_sizes,
        make_forest,
        month_name,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Add the temperature groups

    K-means groups daily temperatures into cool, mild, and warm. In each fold we fit the groups on its fitting counties, then apply those groups to its validation counties. The final forest uses groups relearned on all training counties.
    """)
    return


@app.cell(hide_code=True)
def _(KMeans, county_days, make_features, pd):
    temperature_labels = ["Cool", "Mild", "Warm"]

    def fit_temperature_groups(counties):
        days = county_days.loc[county_days["county"].isin(counties), ["mean_temp_c"]]
        return KMeans(n_clusters=3, n_init=10, random_state=618).fit(days)

    def temperature_names(clusterer):
        centers = pd.Series(clusterer.cluster_centers_[:, 0])
        return dict(zip(centers.sort_values().index, temperature_labels))

    def make_weather_features(rows, clusterer):
        features = make_features(rows)
        groups = clusterer.predict(rows[["mean_temp_c"]])
        names = temperature_names(clusterer)
        for label in range(3):
            features[f"Temperature · {names[label]}"] = groups == label
        return features

    return (
        fit_temperature_groups,
        make_weather_features,
        temperature_labels,
        temperature_names,
    )


@app.cell
def _(
    base_cv_scores,
    base_models,
    cv_splits,
    fit_temperature_groups,
    leaf_sizes,
    make_forest,
    make_weather_features,
    score_predictions,
    train_rows,
    train_target,
):
    weather_name = "Random forest (month + region + temperature group)"
    _weather_folds = []
    for _fit_index, _validation_index in cv_splits:
        _fit_rows = train_rows.iloc[_fit_index]
        _groups = fit_temperature_groups(_fit_rows["county"].unique())
        _weather_folds.append((
            make_weather_features(_fit_rows, _groups),
            make_weather_features(train_rows.iloc[_validation_index], _groups),
        ))

    _weather_scores = []
    for _leaf in leaf_sizes:
        _forest = make_forest(_leaf)
        _scores = []
        for (_fit_index, _validation_index), (_fit_x, _validation_x) in zip(cv_splits, _weather_folds):
            _forest.fit(_fit_x, train_target.iloc[_fit_index])
            _prediction = _forest.predict(_validation_x)
            _scores.append(score_predictions(train_target.iloc[_validation_index], _prediction)["Macro F1"])
        _weather_scores.append(sum(_scores) / len(_scores))

    _best_leaf = leaf_sizes[_weather_scores.index(max(_weather_scores))]
    final_temperature_groups = fit_temperature_groups(train_rows["county"].unique())
    _weather_x = make_weather_features(train_rows, final_temperature_groups)
    fitted_models = base_models.copy()
    fitted_models[weather_name] = make_forest(_best_leaf).fit(_weather_x, train_target)

    _cv_scores = base_cv_scores.copy()
    _cv_scores[weather_name] = max(_weather_scores)
    preferred_name = max(_cv_scores, key=_cv_scores.get)
    print(f"Forest with temperature: leaf size {_best_leaf}, macro F1 {max(_weather_scores):.3f} "
          f"(range {min(_weather_scores):.3f}–{max(_weather_scores):.3f}).")
    return (
        final_temperature_groups,
        fitted_models,
        preferred_name,
        weather_name,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Evaluation

    We compare all models on the same six held-out counties. Accuracy is the share of correct guesses. Macro F1 gives the three species equal weight, so success on the most frequent species contributes just as much as success on either of the rarer ones. The comparison below is calculated from the current CSV.
    """)
    return


@app.cell(hide_code=True)
def _(
    baseline_class,
    bee_records,
    final_temperature_groups,
    fitted_models,
    forest_name,
    make_features,
    make_weather_features,
    month_columns,
    month_name,
    month_names,
    pd,
    preferred_name,
    score_predictions,
    species_names,
    test_counties,
    weather_name,
):
    _rows = bee_records.loc[bee_records["county"].isin(test_counties["county"])].reset_index(drop=True)
    _test_features = make_features(_rows)
    _test_inputs = {
        weather_name: make_weather_features(_rows, final_temperature_groups),
        month_name: _test_features[month_columns],
    }
    test_species = _rows["species"]
    test_forest_probabilities = {
        _name: pd.DataFrame(
            fitted_models[_name].predict_proba(_test_inputs.get(_name, _test_features)),
            columns=fitted_models[_name].classes_,
            index=test_species.index,
        )
        for _name in (forest_name, weather_name)
    }
    _predictions = {"Most common species": [baseline_class] * len(test_species)}
    for _name, _model in fitted_models.items():
        _predictions[_name] = _model.predict(_test_inputs.get(_name, _test_features))
    test_scores = pd.DataFrame([
        {"Model": name, "Correct": int((test_species == prediction).sum()),
         **score_predictions(test_species, prediction)}
        for name, prediction in _predictions.items()
    ]).set_index("Model")

    _preferred = _predictions[preferred_name]
    confusion = pd.crosstab(test_species, pd.Series(_preferred, name="Predicted")).reindex(
        index=species_names, columns=species_names, fill_value=0
    )
    _mistakes = _rows.assign(wrong=test_species.ne(_preferred))
    errors_by_month = _mistakes.groupby("month")["wrong"].agg(Records="size", Errors="sum").rename(index=month_names)
    errors_by_month["Error rate"] = errors_by_month["Errors"] / errors_by_month["Records"]
    print(f"Held-out bee records: {len(test_species):,}")
    test_scores.assign(Accuracy=test_scores["Accuracy"].map("{:.1%}".format)).round(3)
    return confusion, errors_by_month, test_forest_probabilities, test_species


@app.cell(hide_code=True)
def _(ConfusionMatrixDisplay, confusion, plt, preferred_name):
    _figure, _axes = plt.subplots(figsize=(6, 4.6), layout="constrained")
    ConfusionMatrixDisplay(confusion_matrix=confusion.to_numpy(), display_labels=confusion.index).plot(
        cmap="Blues", colorbar=False, ax=_axes,
    )
    _axes.set(xlabel="Predicted species", ylabel="Recorded species", title=preferred_name)
    _axes.tick_params(axis="x", labelrotation=20)
    plt.close(_figure)
    _figure
    return


@app.cell(hide_code=True)
def _(confusion, errors_by_month):
    _mistakes = confusion.copy()
    for _species in _mistakes.index:
        _mistakes.loc[_species, _species] = 0
    _wrong = _mistakes.stack()
    _actual, _predicted = _wrong.idxmax()
    _top_month = errors_by_month["Error rate"].idxmax()
    _errors = int(errors_by_month.loc[_top_month, "Errors"])
    _records = int(errors_by_month.loc[_top_month, "Records"])
    print(f"Most common error: {_actual.lower()} predicted as {_predicted.lower()} "
          f"({int(_wrong.max())} records).")
    print(f"Highest monthly error rate: {_top_month}, {_errors} of {_records} records.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### ROC curves by species

    Each panel compares one bee species with the other two. The curve shows how often the model finds that species and how often it raises a false alarm as the probability cutoff changes. AUC describes how well probabilities rank records across cutoffs. Accuracy and macro F1 describe the labels the models pick.
    """)
    return


@app.cell(hide_code=True)
def _(
    RocCurveDisplay,
    forest_name,
    plt,
    species_names,
    test_forest_probabilities,
    test_species,
    weather_name,
):
    _fig, _axes = plt.subplots(1, len(species_names), figsize=(8.4, 3.3), sharex=True, sharey=True, layout="constrained")
    _forests = [
        (forest_name, "Month + region", "#536377"),
        (weather_name, "With temperature", "#16776F"),
    ]
    for _ax, _species in zip(_axes, species_names):
        _ax.plot([0, 1], [0, 1], color="#9AA5B3", linestyle="--", linewidth=1)
        for _model, _label, _color in _forests:
            RocCurveDisplay.from_predictions(
                test_species.eq(_species),
                test_forest_probabilities[_model][_species],
                name=_label,
                ax=_ax,
                curve_kwargs={"color": _color, "linewidth": 1.7},
            )
        _ax.set(
            title=_species,
            xlabel="",
            ylabel="",
            xlim=(-0.025, 1.025),
            ylim=(-0.025, 1.025),
            xticks=[0, 0.5, 1.0],
            yticks=[0, 0.5, 1.0],
        )
        _ax.set_aspect("equal", adjustable="box")
        _ax.legend(loc="lower right", fontsize=7, frameon=False)
    _fig.supxlabel("False positive rate", fontsize=10)
    _fig.supylabel("True positive rate", fontsize=10)
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Answer

    On the **2025 reference data**, the forest scored 0.262 macro F1 with month alone and 0.327 with month and region. That gain is consistent with M2's finding that the share of carpenter bee records fell farther north. Adding temperature groups raised macro F1 to **0.404** and yielded **five more correct predictions** on the same test records.

    The split importance below shows which features the fitted forest used most. Month and temperature can carry overlapping information. The results describe the species people recorded in these counties. Observer activity can influence those records, and the scores measure predictive usefulness for this split.
    """)
    return


@app.cell(hide_code=True)
def _(
    fitted_models,
    month_columns,
    pd,
    region_names,
    temperature_labels,
    weather_name,
):
    _forest = fitted_models[weather_name]
    feature_importance = pd.Series(
        _forest.feature_importances_, index=_forest.feature_names_in_
    ).sort_values(ascending=False)
    importance_by_type = pd.Series({
        "Month": feature_importance[month_columns].sum(),
        "Region": feature_importance[[f"Region · {name}" for name in region_names]].sum(),
        "Temperature": feature_importance[[f"Temperature · {name}" for name in temperature_labels]].sum(),
    })
    print("Split importance: " + ", ".join(f"{name} {value:.0%}" for name, value in importance_by_type.items()))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### County-day temperature groups

    The three bands are ordered by their training centers, from cool to warm. Each county-day contributes one temperature to the grouping, including days with zero bee observations. The chart compares the recorded species mix within each band. Its labels give the number of bee records in each band.
    """)
    return


@app.cell(hide_code=True)
def _(
    county_days,
    final_temperature_groups,
    pd,
    plt,
    species_names,
    temperature_labels,
    temperature_names,
):
    _days = county_days.copy()
    _labels = final_temperature_groups.predict(_days[["mean_temp_c"]])
    _days["Temperature group"] = pd.Series(_labels).map(temperature_names(final_temperature_groups))
    _centers = {name: final_temperature_groups.cluster_centers_[label, 0]
                for label, name in temperature_names(final_temperature_groups).items()}
    print("Training temperature centers: " + ", ".join(
        f"{name.lower()} {_centers[name]:.1f}°C" for name in temperature_labels
    ))
    _grouped = _days.groupby("Temperature group")
    _counts = _grouped[species_names].sum().reindex(temperature_labels)
    _totals = _counts.sum(axis=1)
    temperature_species_shares = _counts.div(_totals, axis=0).mul(100)

    _fig, _ax = plt.subplots(figsize=(6.4, 2.55), layout="constrained")
    _left = pd.Series(0.0, index=temperature_labels)
    _labels = [f"{name} ({_totals.loc[name]:,})" for name in temperature_labels]
    for _species, _color in zip(species_names, ["#DAA442", "#367F80", "#735D91"]):
        _width = temperature_species_shares[_species]
        _ax.barh(_labels, _width, left=_left, color=_color, label=_species, height=0.55)
        _left += _width
    _ax.set(xlim=(0, 100), xlabel="Share of focal bee records (%)")
    _ax.invert_yaxis()
    _ax.spines[["top", "right", "left"]].set_visible(False)
    _ax.tick_params(axis="y", length=0)
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False)
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Summary of findings

    **2025 reference results.** The evaluation above recomputes these scores when the input changes.

    Could we guess which of three bee species someone recorded from the month, the part of Michigan's Lower Peninsula they were in, and the temperature that day? Our earlier analysis found that the bees were recorded at different times of year and that carpenter bees made up a smaller share of records farther north. We used those findings to make predictions for 282 records from six counties we kept out of training.

    Always guessing bumble bee was right about 65% of the time. The model using month and region also got about 65% right. When we added whether the day was cool, mild, or warm, it got 66% right. That meant five more correct guesses, including eight more honey bees and one more carpenter bee, with four fewer bumble bees right. Month was the strongest clue. The model still missed most honey bees and carpenter bees.

    We worked with records people chose to submit in 2025. Their choices about where and when to look can shape these results. We also used these same six counties in our earlier temperature check. A new set of records would tell us whether the gain holds elsewhere.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Decision log

    The numerical evidence below describes the original 2025 comparison.

    ### 1. Add temperature groups

    **Decision.** Add cool, mild, and warm to the forest's month and region features. **Alternative.** Use month and region alone.

    **Evidence.** Validation macro F1 rose from 0.318 to 0.340. Test macro F1 rose from 0.327 to 0.404. **Consequence.** We show both forests. The temperature forest got five more 2025 test records right.

    ### 2. Tune the minimum leaf size

    **Decision.** Use one observation per leaf as the minimum for the temperature forest. **Alternative.** Require at least five observations.

    **Evidence.** Mean training-fold macro F1 was 0.340 at one, 0.325 at five, and 0.274 at twenty. **Consequence.** We fit the final model on all 18 training counties with the selected setting.

    ### 3. Give species equal weight

    **Decision.** Compare by macro F1 and also report accuracy. **Alternative.** Compare by accuracy alone.

    **Evidence.** Always guessing bumble bee gave 64.9% accuracy and 0.262 macro F1. The temperature forest gave 66.3% and 0.404. **Consequence.** The comparison reflects changes for less common species as well as the total correct.
    """)
    return


if __name__ == "__main__":
    app.run()
