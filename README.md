# Machine Learning-Based Air Quality Classification System

## Project Overview

This project develops a machine learning-based system to classify air quality into six AQI categories using pollutant measurements. It uses historical air-quality data from India to investigate classification performance, temporal evaluation, and generalization across cities, with the longer-term goal of exploring how a classification pipeline developed using available Indian data could be adapted to the Pakistani context.

**Project status:** In progress — dataset evaluation, preprocessing, model comparison, generalization experiments, and preliminary inference-pipeline development have been completed. A Random Forest model has been selected for the current inference prototype. Application development and further data-ingestion work remain pending.

This is an **air-quality classification project, not a forecasting system**. The current model predicts an AQI category from pollutant measurements; it does not forecast future air quality.

## Dataset

### Primary Dataset

The primary dataset is the Indian Air Quality dataset by Rohan Rao, obtained from Kaggle.

- **Dataset:** [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
- **Original file:** `city_hour.csv`
- **Time period:** January 2015 – July 2020
- **Observations:** 707,875
- **Cities:** 26
- **Original columns:** 16
- **Labelled observations:** 578,795

The original dataset contains hourly air-quality measurements from multiple Indian cities.

### Input Features

The current classification pipeline uses ten pollutant features:

- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene

Toluene and Xylene are excluded from the current model feature set because of their missingness and the selected preprocessing and modelling scope. City and Datetime are retained as contextual metadata for temporal and city-level analysis, not used as model input features.

### Target Variable

The target is `AQI_Bucket`, which contains six categories:

- Good
- Satisfactory
- Moderate
- Poor
- Very Poor
- Severe

The numerical `AQI` column is excluded from model inputs because it is directly associated with the construction of the target categories and could introduce target leakage. An audit found that the available AQI values reproduced all 578,795 corresponding target labels, with zero mismatches.

After excluding observations with missing target labels, 578,795 labelled observations remain.

### Pakistani Data Investigation

Additional Pakistani air-quality datasets have been explored to investigate their potential for supplementary analysis and external evaluation.

A dataset associated with `Saba-Gul/Forecasting-Air-Quality-Index` was examined. It appears to cover six stations across Lahore, Multan, and Gujranwala during approximately 2017–2020.

The Ahsan Neural Pakistan air-quality dataset was also investigated. It was not accepted as a reliable cross-dataset benchmark because PM2.5 alone reproduced its target labels perfectly and only six of the ten features used by the primary model overlapped.

Consequently, **the current model has not been established as validated on Pakistani air-quality data**. Further investigation is required before a meaningful external evaluation can be conducted.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib
- Git and GitHub
- Streamlit (planned application interface)

## Data Preparation and Preprocessing

### Data Cleaning and Quality Investigation

The original dataset was examined for missing values, duplicate observations, invalid measurements, extreme pollutant readings, and inconsistencies in the target variable.

An initial data-quality audit found no exact duplicate rows, duplicate city-timestamp combinations, or negative pollutant values.

Several extreme pollutant readings were identified, including:

- 193 PM2.5 readings of 999.99.
- 41 PM10 readings of 999.99.
- 75 PM2.5 readings of 995.00, all recorded in Hyderabad.

These values were not automatically removed. Extreme measurements may represent genuine pollution events, so their treatment requires a defensible data-cleaning policy.

### Missing-Data Analysis

Missingness was examined across pollutant features, AQI categories, years, and chronological data partitions.

Initial missingness across the original dataset included:

| Feature | Missing values |
|---|---:|
| Xylene | 64.39% |
| PM10 | 41.92% |
| NH3 | 38.50% |
| Toluene | 31.16% |
| Benzene | 23.12% |
| PM2.5 | 20.50% |

Further analysis of the 578,795 labelled observations found that 313,469 observations (54.16%) had at least one missing value among the ten selected pollutant features. The remaining 265,326 observations (45.84%) were complete across those features.

Missingness varied across AQI categories and years. For example, PM10 missingness ranged from 72.33% in 2015 to 8.86% in 2020 within the labelled observations.

Median imputation was selected for the current modelling pipeline. The imputer was fitted **using the training partition only**, preventing validation and test information from influencing the imputation values.

The fitted imputer is saved separately and reused during inference.

### Chronological Train, Validation, and Test Split

A chronological three-way split was used to evaluate the model on later observations rather than randomly mixing earlier and later records.

| Partition | Observations | Start | End |
|---|---:|---|---|
| Training | 242,225 | 2015-01-01 16:00 | 2018-07-09 07:00 |
| Validation | 130,370 | 2018-07-09 08:00 | 2019-05-26 12:00 |
| Test | 206,200 | 2019-05-26 13:00 | 2020-07-01 00:00 |

The split preserves chronological ordering. The training partition is used to fit preprocessing and model parameters, while validation data supports model comparison and selection.

**Evaluation limitation:** The test partition has already been used in earlier model experiments. It should therefore not be treated as a completely untouched final holdout when interpreting the reported results.

### Processed Dataset Export

A cleaned and imputed dataset was exported with the following information:

- City and Datetime metadata.
- Ten selected pollutant features.
- AQI_Bucket target labels.
- Train, validation, and test partition identifiers.

The exported dataset contains 578,795 observations and 14 columns.

Verification checks included missing-value counts, non-finite pollutant values, duplicate rows, chronological ranges, and target distributions across the three partitions.

## Model Development and Evaluation

### Historical Baseline Experiments

Initial Decision Tree experiments were conducted using complete-case observations and a random 80/20 split.

| Features | Rows retained | Accuracy |
|---|---:|---:|
| PM2.5 | 547,760 | 55.24% |
| PM10 | 399,932 | 58.21% |
| PM2.5 + PM10 | 381,538 | 60.39% |
| PM2.5 + PM10 + NO + NO2 + NOx | 353,347 | 61.42% |
| Ten pollutants | 265,326 | 64.51% |

These experiments were exploratory. Each feature combination retained a different number of observations because of missing values, so the accuracy differences cannot be attributed to feature selection alone. They also used a different evaluation setup from the subsequent chronological experiments.

A shallow Decision Tree and Dummy Classifier were subsequently evaluated as chronological baselines. These experiments established a reference point for assessing whether pollutant measurements could provide useful classification performance beyond a simple majority-class prediction.

### Model Comparison

Several classification algorithms and configurations were investigated, including:

- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- Logistic Regression
- Linear Support Vector Machine

Model evaluation considered accuracy, macro F1, weighted F1, class-specific precision and recall, and confusion matrices.

Macro F1 received particular attention because the six AQI categories are imbalanced. Accuracy alone can conceal poor recognition of less frequent categories.

Class weighting was also investigated. It improved recognition for some categories but introduced trade-offs in other classes, demonstrating the need to consider class-specific performance during model selection.

### Selected Random Forest Model

A Random Forest configuration was selected for the current inference prototype.

| Parameter | Value |
|---|---|
| Model | RandomForestClassifier |
| Number of estimators | 200 |
| Maximum depth | 10 |
| Minimum samples per leaf | 5 |
| Minimum samples to split | 10 |
| Maximum features | sqrt |
| Class weight | balanced |
| Random state | 42 |

The selected model uses the ten pollutant features and the median imputer fitted on the training partition.

### Final Validation Results

The selected model was evaluated in a separate final evaluation notebook.

| Metric | Validation result |
|---|---:|
| Accuracy | 0.5954 |
| Macro F1 | 0.5544 |
| Weighted F1 | 0.5998 |

These results provide the current validation benchmark for the selected configuration. They do not establish that the model is universally optimal or ready for production deployment.

## Generalization Investigation

Generalization was investigated to understand how well the model performs beyond the overall chronological validation benchmark.

### Temporal Generalization

Validation performance was examined across the later chronological period and across individual AQI categories.

This analysis helps identify changes in performance over time and highlights categories that may be more difficult to classify under changing data distributions.

### City-Held-Out Evaluation

Additional experiments evaluated the model on cities excluded from the corresponding training partitions.

Selected results included:

| Held-out city | Accuracy | Macro F1 |
|---|---:|---:|
| Gurugram | 0.4903 | 0.4325 |
| Lucknow | 0.5815 | 0.4786 |
| Patna | 0.4696 | 0.3941 |

Performance varied across cities, indicating that the model's ability to generalize to unseen locations is not uniform.

These experiments provide evidence of the challenges associated with geographical generalization. They do not establish reliable performance across all Indian cities or Pakistani locations.

### Cross-Dataset Investigation

The Ahsan Neural Pakistan dataset was examined as a possible source for supplementary evaluation. However, target-label reproducibility and feature compatibility concerns prevented its use as a reliable cross-dataset benchmark.

Further work is needed to identify suitable external datasets with compatible features, target definitions, and measurement conditions.

## Inference Pipeline

A preliminary inference module has been implemented in `src/models/predict.py`.

The module:

- Loads the saved Random Forest model and fitted median imputer.
- Caches the loaded artifacts to avoid repeatedly loading them.
- Validates incoming DataFrame inputs.
- Checks for missing required feature columns.
- Converts pollutant measurements to numeric values.
- Rejects infinite values.
- Applies the saved median imputer to missing measurements.
- Produces predicted AQI categories and prediction-confidence values.

The model and preprocessing artifacts are stored separately:

- `models/random_forest_final.joblib`
- `models/median_imputer.joblib`
- `models/model_metadata.json`

The inference pipeline is intended to provide the prediction functionality for the planned application prototype. Further verification and application-level testing remain necessary.

## Current Findings

The work completed so far suggests that:

1. Pollutant measurements contain useful information for classifying the six AQI categories.
2. Missing data substantially affects the number and composition of observations available for training.
3. Median imputation allows the model to use more observations than complete-case deletion.
4. Class weighting can improve minority-class recognition but may reduce performance in other categories.
5. A Random Forest configuration provides the current selected model for the inference prototype.
6. Macro F1 and class-specific recall are important for understanding performance across imbalanced AQI categories.
7. Temporal and geographical differences affect classification performance.
8. Performance on unseen cities varies, and generalization to Pakistani data has not yet been established.

These findings represent progress toward a classification system, not evidence of a fully validated or production-ready solution.

## Limitations

- The primary dataset is from India rather than Pakistan.
- Performance on Pakistani air-quality data has not been established.
- Performance on unseen cities varies.
- The chronological test partition has already been used in earlier experiments and is not a pristine final holdout.
- AQI category distributions differ across chronological partitions.
- The original dataset's AQI labels have not been independently verified in full against an authoritative AQI calculation standard.
- Extreme pollutant measurements require careful interpretation rather than automatic removal.
- The Ahsan Neural dataset was not considered sufficiently compatible for reliable cross-dataset benchmarking.
- The current inference pipeline and model have not yet undergone complete application-level or production-readiness testing.

## Repository Structure

```text
air-quality-classification/
├── data/
│   ├── raw/
│   └── processed/
│       └── air_quality_india_cleaned_imputed.csv
├── models/
│   ├── random_forest_final.joblib
│   ├── median_imputer.joblib
│   └── model_metadata.json
├── notebooks/
│   ├── 05_model_comparison_and_evaluation.ipynb
│   └── 06_final_model_evaluation.ipynb
├── src/
│   └── models/
│       └── predict.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Remaining Work

### Inference and Application

1. Complete inference-pipeline verification and edge-case testing.
2. Develop a Streamlit application prototype that accepts pollutant measurements and displays predicted AQI categories and confidence values.
3. Test the model and application using realistic input scenarios.

### Data Ingestion and Adaptability

1. Investigate a preliminary data-ingestion pipeline for new air-quality observations.
2. Examine how incoming datasets can be validated and transformed into the model's required feature format.
3. Investigate differences in feature availability, units, measurement frequency, and missingness across data sources.
4. Assess the feasibility of adapting the pipeline to compatible Pakistani air-quality datasets.

### Documentation and Reproducibility

1. Finalize the model and preprocessing documentation.
2. Document dataset attribution and verify the original dataset's redistribution terms.
3. Maintain clear records of model limitations, evaluation methodology, and future improvements.

## Dataset Attribution and Licensing

The primary dataset was created by Rohan Rao and obtained from Kaggle:

[Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)

The repository's MIT License applies to the project software and documentation authored for this repository. It does not automatically apply to third-party datasets or other externally sourced material. The original dataset's redistribution terms should be checked independently before redistributing its contents.