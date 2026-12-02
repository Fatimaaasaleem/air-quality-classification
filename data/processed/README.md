# Processed Indian Air Quality Dataset

## 1. Dataset Overview

This dataset contains cleaned and imputed hourly air-quality observations from the City Hour dataset in Rohan Rao's [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) collection.

It is used in the Machine Learning-Based Air Quality Classification System internship project.

- Total observations: 578,795
- Total columns: 14
- Cities: 26
- Date range: 1 January 2015 – 1 July 2020
- Target variable: `AQI_Bucket`

## 2. Dataset Structure

The dataset contains:

- `City`: City associated with the observation.
- `Datetime`: Observation timestamp.
- Ten pollutant measurements: `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, and `Benzene`.
- `AQI_Bucket`: Air-quality classification target.
- `split`: Chronological partition identifier (`train`, `validation`, or `test`).

The original numerical `AQI` column and other unused features were excluded to prevent target leakage and maintain consistency with the model experiments.

## 3. Data Cleaning and Preprocessing

- Observations without an `AQI_Bucket` label were removed.
- The ten selected pollutant features were retained.
- Observations were sorted chronologically.
- Missing pollutant values were imputed using the median strategy.
- The median imputer was fitted exclusively on the training partition.
- The fitted imputer was subsequently applied to validation and test partitions.
- No missing or non-finite values remain in the exported dataset.

## 4. Chronological Data Splitting

| Partition | Observations | Date range |
|---|---:|---|
| Training | 242,225 | 2015-01-01 to 2018-07-09 |
| Validation | 130,370 | 2018-07-09 to 2019-05-26 |
| Testing | 206,200 | 2019-05-26 to 2020-07-01 |
| **Total** | **578,795** | |

Splitting was performed using unique timestamps to preserve chronological ordering.

## 5. Target Distribution

The target variable contains six air-quality categories:

| Category | Training | Validation | Testing |
|---|---:|---:|---:|
| Good | 10,434 | 4,378 | 23,799 |
| Satisfactory | 63,431 | 38,766 | 87,237 |
| Moderate | 83,876 | 49,578 | 65,537 |
| Poor | 34,947 | 16,502 | 15,205 |
| Very Poor | 34,166 | 13,326 | 9,963 |
| Severe | 15,371 | 7,820 | 4,459 |

## 6. Important Notes and Limitations

- Imputation statistics were learned from training data only.
- The validation and test partitions retain their original chronological separation.
- Class distributions vary across partitions.
- The test partition has already been used during model evaluation in this project; it should not be described as an untouched final test set.
- `City` and `Datetime` are retained for traceability and analysis, not as model input features.
- The dataset represents the selected Indian city-level observations and does not establish generalization to all geographical regions.

## 7. Source and Attribution

Rohan Rao, *Air Quality Data in India*, Kaggle.

Source: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

Licence: Verify the original Kaggle dataset licence before redistribution.

## 8. File

`air_quality_india_cleaned_imputed.csv`

This file contains the processed observations used in the project's model experiments.