# Titanic Data Cleaning

Auditing and cleaning the Titanic passenger dataset: a data quality report, a justified null-handling strategy per column, duplicate checks, format standardisation, IQR outlier handling, dtype fixes, and a before-vs-after summary. The final output is `cleaned_data.csv`.

> Level 1 · Task 3 of the Data Analytics series

## Dataset

[Titanic (Kaggle)](https://www.kaggle.com/c/titanic/data), loaded from [datasciencedojo/datasets](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv): 891 passengers, 12 columns.

## Data Quality Report (raw data)

| Check | Finding |
|---|---|
| Nulls | `Cabin` 687 (77.1%), `Age` 177 (19.9%), `Embarked` 2 (0.2%) |
| Duplicates | 0 full duplicates, 0 repeated `PassengerId` |
| Dtype problems | `Survived`, `Pclass`, `Sex`, `Embarked` are categorical but stored as numbers or strings; `Cabin` mixes several formats |
| Format issues | 2 `Name` values with stray whitespace. `Sex` and `Embarked` were already consistent. No date columns |
| Value anomalies | 15 passengers with `Fare = 0` (real crew and staff tickets); fractional ages (7 infants under 1, plus estimated ages) |

## Cleaning Decisions

### Null handling

| Column | Strategy | Why |
|---|---|---|
| `Age` | Median of the passenger's `Pclass` + `Title` group | Age depends strongly on class and title; the median resists skew |
| `Cabin` | Not imputed. Replaced by `HasCabin` and `Deck`, raw column dropped | 77% missing; missing itself carries signal |
| `Embarked` | Mode (Southampton) | Only 2 rows; Southampton is the dominant port |

### Duplicates

None found, so none removed. Shared ticket numbers are families travelling together, not duplicate records.

### Format standardisation

`Sex` becomes `Male` / `Female`, `Embarked` becomes full port names (Southampton, Cherbourg, Queenstown), and text whitespace is stripped.

### Outliers (IQR method)

| Column | Outliers | Decision |
|---|---|---|
| `Age` | 22 (2.5%) | Keep: real elderly passengers |
| `Fare` | 116 (13.0%) | Keep `Fare`, add `Fare_capped` (capped at the IQR upper fence of 65.63) |
| `SibSp` | 46 (5.2%) | Keep: real family sizes |
| `Parch` | 213 (23.9%) | Keep: the IQR fences collapse to `[0, 0]` on this sparse count column, so every non-zero value is flagged. This reflects a limit of the method, not bad data |

![Outlier boxplots](images/outlier_boxplots.png)

### Data types

Categorical columns converted to `category`, integers downcast (`int8` / `int16`), floats to `float32`.

## Before vs After

| Metric | Before | After |
|---|---|---|
| Rows | 891 | 891 |
| Columns | 12 | 15 |
| Total null cells | 866 | 0 |
| Duplicate rows | 0 | 0 |
| Memory (KB) | 285.6 | 135.8 |

New columns: `Title`, `Deck`, `HasCabin`, `Fare_capped`. Dropped column: `Cabin`.

Age before vs after imputation:

| | Before (714 known) | After (891) |
|---|---|---|
| Mean | 29.70 | 29.14 |
| Median | 28.00 | 26.00 |
| Std | 14.53 | 13.49 |

![Age before vs after](images/age_before_after.png)

## Limitations

- Imputed ages are estimates, not observed values.
- `category` dtypes are not preserved in a CSV, so re-apply them after reading `cleaned_data.csv`.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn jupyter
# place titanic.csv in this folder, then:
jupyter notebook DataAnalytics-L1-DataCleaning.ipynb
```

## Repository Structure

```
├── DataAnalytics-L1-DataCleaning.ipynb
├── titanic.csv            # raw data
├── cleaned_data.csv       # output
├── images/                # plots used in this README
└── README.md
```
