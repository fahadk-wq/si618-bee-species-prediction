# Bee Species Prediction — SI 618 Milestone 3

Can the month, region, and daily temperature help predict which bee species appears in an iNaturalist observation? This University of Michigan team project studies that question using records from Michigan's Lower Peninsula in 2025.

**Team:** Group 4 — Ankith, Minhai Li, and Fahad Alobaid. This is team work, not a claim that Fahad wrote every part alone. The original notebook credits all three members and discloses AI assistance.

## Problem and approach

The target is the species in one submitted observation: honey bee, bumble bee, or carpenter bee. It is not a prediction of bee abundance or a diagnosis from an image.

We combine county-day species counts with temperature, expand the counts into observation records, and compare logistic regression and random forests. A K-means step groups temperatures into cool, mild, and warm. Temperature grouping is fitted using training counties only.

The models use **2,483 training records from 18 counties**. Six different counties provide **282 test records**. Cross-validation also keeps counties together.

## Verified results

These results were recalculated from the included CSV using the notebook's original model and evaluation cells.

| Model | Correct / 282 | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Most common species | 183 | 64.9% | 0.262 |
| Logistic regression: month + region | 180 | 63.8% | 0.280 |
| Random forest: month + region | 182 | 64.5% | 0.327 |
| Random forest: month only | 183 | 64.9% | 0.262 |
| Random forest: month + region + temperature group | 187 | 66.3% | 0.404 |

![Comparison of verified Macro F1 scores](evaluation.png)

Adding temperature raised test Macro F1 from **0.327 to 0.404** and added five correct predictions. A separate improvement to 0.489 was discussed earlier, but that version was not found in these files and is not claimed here.

## Files and tools

- `SI618_M3_group4.py`: interactive marimo notebook and model code.
- `M3_county_days.csv`: the 4,416-row county-day input table.
- `report.html`: executed notebook report; download and open it in a browser.
- `results.json`: recalculated evaluation values.
- `evaluation.png`: chart based on those values.
- `requirements.txt`: versions used for this review.

Python, marimo, pandas, NumPy, scikit-learn, and Matplotlib.

## Run the project

Use Python 3.13 or newer. Create a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
marimo edit SI618_M3_group4.py
```

To create a fresh report:

```bash
marimo export html SI618_M3_group4.py -o report.html --force
```

The CSV stays next to the notebook. Running this version does not require an API key or a live data download.

## Data and privacy

The included table contains county, region, date, temperature, and species counts. It has no observer names, account IDs, patient records, exact observation coordinates, or credentials. Raw observation exports and course submission documents are excluded.

The original analysis combines iNaturalist observations with [NOAA nClimGrid-Daily](https://www.ncei.noaa.gov/products/land-based-station/nclimgrid-daily). The saved table is included for reproducing this analysis. This review did not independently rebuild it from the raw source exports or establish a new redistribution license for third-party data.

## Limitations

People choose where and when to submit observations, which can affect the patterns. The classes are imbalanced, the data covers one year, and the test counties were also used in an earlier temperature comparison. The gain needs checking on new records. Daily mean temperature is available after the day ends, so the task is retrospective.

## Contribution and preparation notes

Fahad is a credited member of Group 4. The original file does not assign each code section to a particular member. All team credit and the AI-use disclosure are kept. For this portfolio copy, student login names were removed, the input path was made relative to this folder, and dependency versions were aligned with the tested environment. The model logic was not rewritten.

