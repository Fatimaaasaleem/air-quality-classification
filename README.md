# Machine Learning-Based Air Quality Classification System

A machine learning project that investigates air quality classification using multi-pollutant measurements, with a particular focus on temporal evaluation, feature selection, and geographic generalization across cities.

The system uses a trained Random Forest classifier to predict one of six AQI categories from nine pollutant measurements. A Streamlit application provides individual predictions and batch classification through CSV uploads.

---

## Project Overview

Air pollution is influenced by multiple atmospheric pollutants, and understanding their combined impact is important for air quality assessment.

This project develops a multiclass machine learning classification system using historical air quality observations from Indian cities.

Beyond developing a predictive model, the project investigates an important research question:

**How well does a machine learning-based air quality classification model generalize across different cities and time periods?**

The work includes:

- Data cleaning and preprocessing.
- Exploratory data analysis.
- Chronological training, validation, and testing.
- Machine learning model comparison.
- Feature selection and performance improvement.
- Final model evaluation on an untouched chronological test set.
- Geographic generalization analysis using unseen cities.
- A Streamlit application for individual and batch predictions.

## Dataset

**Dataset:** City Hour Air Quality Dataset (India)

| Property | Description |
|---|---|
| Original observations | 707,875 |
| Original columns | 16 |
| Number of cities | 26 |
| Time coverage | January 2015 – July 2020 |
| Target variable | `AQI_Bucket` |
| Final labelled observations | 578,795 |
| Processed dataset dimensions | 578,795 × 14 |

### Target Classes

The classification task contains six AQI categories:

1. Good
2. Satisfactory
3. Moderate
4. Poor
5. Very Poor
6. Severe

The numerical AQI column was excluded from predictor features to prevent target leakage.

## Methodology

### 1. Data Preprocessing

The dataset underwent preprocessing to prepare it for machine learning.

Key steps included:

- Handling missing values.
- Preparing pollutant features.
- Removing unsuitable or unnecessary columns.
- Excluding numerical AQI to prevent target leakage.
- Preparing the target variable for multiclass classification.
- Applying median imputation.

Median imputation was fitted using training data only to prevent information leakage from validation and test observations.

### 2. Chronological Data Splitting

Instead of randomly splitting observations, the project used chronological splitting to better represent prediction on future observations.

The first 80% of unique timestamps were allocated to development, while the final 20% were reserved for testing.

The development portion was further divided chronologically into training and validation sets.

| Partition | Observations |
|---|---:|
| Training | 242,225 |
| Validation | 130,370 |
| Test | 206,200 |
| **Total** | **578,795** |

The final test set remained untouched during model selection, feature selection, and hyperparameter tuning.

### 3. Model Development and Comparison

Multiple machine learning experiments were conducted to investigate classification performance.

A ten-feature Random Forest was initially established as the baseline model.

Further feature-selection experiments revealed that removing `NO` improved all three validation metrics.

This resulted in a nine-feature model with consistently better validation performance.

### 4. Final Feature Selection

The final model uses the following nine pollutant features:

| Feature | Description |
|---|---|
| PM2.5 | Fine particulate matter |
| PM10 | Inhalable particulate matter |
| NO2 | Nitrogen dioxide |
| NOx | Nitrogen oxides |
| NH3 | Ammonia |
| CO | Carbon monoxide |
| SO2 | Sulphur dioxide |
| O3 | Ground-level ozone |
| Benzene | Volatile organic compound |

The removal of `NO` produced a modest but consistent improvement across accuracy, macro F1, and weighted F1.

## Model Performance

### Baseline vs. Improved Validation Performance

The initial ten-feature Random Forest was compared against the improved nine-feature model using the same validation methodology.

| Metric | Baseline (10 Features) | Improved (9 Features) | Improvement |
|---|---:|---:|---:|
| Accuracy | 0.5954 | 0.5991 | +0.0037 |
| Macro F1 | 0.5544 | 0.5589 | +0.0045 |
| Weighted F1 | 0.5998 | 0.6032 | +0.0034 |

The improvements correspond to:

- Accuracy: +0.37 percentage points.
- Macro F1: +0.45 percentage points.
- Weighted F1: +0.34 percentage points.

Removing `NO` improved all three validation metrics. Although the improvement was modest, its consistency supported selecting the nine-feature configuration.

### Final Frozen Model

**Selected algorithm:** Balanced Random Forest Classifier.

Final configuration:

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    min_samples_split=10,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
```

The model was selected using validation performance and subsequently frozen before final test evaluation.

### Final Chronological Test Results

The selected nine-feature model was evaluated on the untouched chronological test set.

| Metric | Final Test Score |
|---|---:|
| Accuracy | **0.6232** |
| Macro F1 | **0.5785** |
| Weighted F1 | **0.6255** |

In percentage terms:

- Accuracy: **62.32%**
- Macro F1: **57.85%**
- Weighted F1: **62.55%**

These are the final test results, not validation results.

### Final Test Classification Report

| AQI Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Good | 0.50 | 0.81 | 0.62 | 23,799 |
| Moderate | 0.67 | 0.57 | 0.62 | 65,537 |
| Poor | 0.37 | 0.44 | 0.40 | 15,205 |
| Satisfactory | 0.72 | 0.66 | 0.69 | 87,237 |
| Severe | 0.62 | 0.68 | 0.65 | 4,459 |
| Very Poor | 0.52 | 0.47 | 0.50 | 9,963 |

**Key observations:**

- Satisfactory achieved the highest F1-score at 0.69.
- Good achieved the highest recall at 0.81.
- Poor had the weakest F1-score at 0.40.
- Performance varied across the six AQI categories.

Macro F1 is particularly important in this multiclass problem because it gives equal importance to each category, whereas accuracy and weighted F1 can be more influenced by the distribution of observations across classes.

## Geographic Generalization Evaluation

An additional experiment investigated whether the selected model could classify observations from cities that were not represented in its training data.

This evaluation used the same Indian dataset. It represents **within-dataset geographic generalization**, not independent external-dataset validation.

### City Distribution

| Group | Number of Cities |
|---|---:|
| Training cities | 18 |
| Test cities | 26 |
| Unseen cities | 8 |

The eight unseen cities were:

- Aizawl
- Bhopal
- Chandigarh
- Coimbatore
- Ernakulam
- Guwahati
- Kochi
- Shillong

### Seen-City vs. Unseen-City Performance

| Metric | Seen Cities | Unseen Cities |
|---|---:|---:|
| Test observations | 161,075 | 45,125 |
| Accuracy | 0.6192 | 0.6373 |
| Macro F1 | 0.5762 | 0.4749 |
| Weighted F1 | 0.6246 | 0.6336 |

An important finding was that accuracy on unseen cities was higher than accuracy on seen cities.

However, unseen-city macro F1 was substantially lower.

This indicates that overall accuracy alone does not adequately describe geographic generalization. Although the model maintained reasonable overall predictive performance on unseen cities, its performance across individual AQI categories was less consistent.

**The model demonstrated reasonable within-dataset geographic transfer in terms of overall accuracy, but its substantially lower macro F1 on unseen cities indicates weaker class-wise generalization.**

### Unseen-City Classification Report

| AQI Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Good | 0.65 | 0.83 | 0.73 | 9,679 |
| Moderate | 0.58 | 0.53 | 0.56 | 11,655 |
| Poor | 0.36 | 0.36 | 0.36 | 2,373 |
| Satisfactory | 0.71 | 0.66 | 0.68 | 19,728 |
| Severe | 0.09 | 0.12 | 0.11 | 82 |
| Very Poor | 0.46 | 0.38 | 0.41 | 1,608 |

The Severe category achieved an F1-score of only 0.11 in the unseen-city subset.

However, this category had only 82 observations, so its limited support must be considered when interpreting the result.

### Individual Unseen-City Performance

| City | Test Observations | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Aizawl | 2,528 | 0.7777 | 0.2915 |
| Coimbatore | 7,610 | 0.7024 | 0.4403 |
| Shillong | 4,762 | 0.7003 | 0.3773 |
| Ernakulam | 3,354 | 0.6521 | 0.2369 |
| Chandigarh | 7,081 | 0.6478 | 0.4618 |
| Bhopal | 6,587 | 0.6364 | 0.4132 |
| Kochi | 3,719 | 0.6160 | 0.3194 |
| Guwahati | 9,484 | 0.5121 | 0.4090 |

These results demonstrate considerable variation between individual unseen cities.

Notable findings:

- Aizawl achieved the highest accuracy at 0.7777, but its macro F1 was only 0.2915.
- Chandigarh achieved the highest unseen-city macro F1 at 0.4618.
- Guwahati had the lowest accuracy at 0.5121.
- Ernakulam had the lowest macro F1 at 0.2369.

These differences reinforce the importance of examining class-wise metrics alongside overall accuracy.

## External Dataset Investigation

A separate Pakistani air-quality dataset associated with Ahsan Neural was investigated as a potential source of external validation.

The dataset contained approximately:

- 21,840 observations.
- 10 cities.
- Three months of coverage.

However, the labels appeared to be derived primarily from PM2.5 thresholds.

Near-perfect results obtained using PM2.5-based prediction raised concerns that the dataset did not provide reliable independent evidence of multi-pollutant AQI classification generalization.

Consequently, this dataset was not accepted as valid external validation for the final model.

**The project does not claim Pakistani validation or international generalization.**

## Streamlit Application

The project includes a Streamlit interface that allows users to interact with the final trained model.

### Application Features

**Individual Prediction**
- Enter pollutant measurements manually.
- Generate an AQI category prediction.
- View prediction confidence.
- View a corresponding health interpretation.

**Batch Prediction**
- Upload CSV files containing pollutant measurements.
- Preview uploaded data.
- Generate predictions for multiple observations.
- View predicted category distributions.
- Identify the most frequently predicted category.
- Identify the highest-risk category detected.
- Download prediction results as a CSV file.

The batch assessment summarizes model predictions. It does not calculate a numerical AQI or an average AQI value.

### Running the Application

From the project root:

```bash
streamlit run app.py
```

## Technology Stack

- **Python** — Main programming language.
- **Pandas** — Data manipulation and preprocessing.
- **NumPy** — Numerical operations.
- **Scikit-learn** — Machine learning and model evaluation.
- **Matplotlib / Seaborn** — Exploratory data analysis and visualization.
- **Joblib** — Model and preprocessing artifact persistence.
- **Streamlit** — Interactive application interface.

## Project Structure

```text
air-quality-classification/
│
├── app.py
│
├── ui/
│   ├── constants.py
│   ├── styles.py
│   ├── pages/
│   │   ├── home.py
│   │   └── about.py
│   └── components/
│       ├── common.py
│       ├── manual_prediction.py
│       └── batch_prediction.py
│
├── src/
│   ├── data/
│   └── models/
│
├── models/
│   ├── random_forest_final.joblib
│   └── median_imputer.joblib
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
└── README.md
```

## Limitations

The project has several limitations that should be considered when interpreting its results:

1. **Class-wise performance:** Predictive performance differs across AQI categories, with the Poor category showing weaker performance in the final chronological test.
2. **Geographic generalization:** Unseen-city macro F1 was substantially lower than seen-city macro F1.
3. **Limited class support:** The Severe category had only 82 observations in the unseen-city test subset.
4. **Dataset scope:** The model was developed using historical Indian air-quality observations.
5. **External validation:** The investigated Pakistani dataset was not considered suitable for independent external validation.
6. **Prediction scope:** The application predicts AQI categories rather than calculating official numerical AQI values.
7. **Input quality:** Missing or incomplete pollutant measurements can affect prediction reliability.

The model should not be interpreted as a universal air-quality classification solution or a replacement for official air-quality monitoring systems.

## Conclusion

This project developed and evaluated a nine-feature balanced Random Forest classifier for multiclass air quality classification.

Removing NO from the initial ten-feature model produced modest but consistent improvements across all three validation metrics.

The final frozen model achieved:

- **62.32% chronological test accuracy**
- **57.85% chronological test macro F1**
- **62.55% chronological test weighted F1**

The geographic generalization experiment revealed an important distinction: unseen cities achieved higher overall accuracy than seen cities, but considerably lower macro F1. This suggests that the model's ability to generalize across cities is not uniform across AQI categories.

Overall, the project demonstrates a complete machine learning workflow involving data preprocessing, chronological evaluation, feature selection, model comparison, final testing, geographic generalization analysis, and application development.

The findings also highlight why evaluating machine learning systems requires more than a single accuracy score.

---

**Final selected model:** Nine-feature Balanced Random Forest Classifier  
**Final chronological test accuracy:** 62.32%  
**Final chronological test macro F1:** 57.85%  
**Final chronological test weighted F1:** 62.55%