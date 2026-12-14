# Machine Learning-Based Air Quality Classification System

A machine learning-based system for classifying air quality into six AQI categories using pollutant measurements. This project investigates not only predictive performance but also how well a trained model generalizes across different cities and chronological periods.

The project combines an experimental machine learning workflow with an interactive Streamlit application for manual and batch air quality predictions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Objective](#research-objective)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Research Methodology](#research-methodology)
- [Model Development](#model-development)
- [Final Model Evaluation](#final-model-evaluation)
- [Geographic Generalization](#geographic-generalization)
- [External Dataset Investigation](#external-dataset-investigation)
- [Research Notebooks](#research-notebooks)
- [Streamlit Application](#streamlit-application)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation and Execution](#installation-and-execution)
- [Running Tests](#running-tests)
- [Limitations](#limitations)
- [Conclusion](#conclusion)

---

## Project Overview

Air pollution is a significant environmental concern, and monitoring air quality is important for understanding potential environmental and public health risks.

This project develops a supervised machine learning system that predicts air quality categories using nine pollutant measurements.

The system uses a Random Forest classifier trained on historical air quality observations from India. Its performance is evaluated using a chronological train-validation-test strategy, followed by additional geographic generalization analysis.

An interactive Streamlit application allows users to enter pollutant measurements manually or upload CSV files to generate predictions.

### Supported AQI Categories

The model predicts six air quality categories:

1. Good
2. Satisfactory
3. Moderate
4. Poor
5. Very Poor
6. Severe

---

## Research Objective

The central research question is:

**How well does a machine learning-based air quality classification model generalize across different cities and chronological periods, rather than simply achieving good performance on randomly selected observations?**

The project investigates:

- Air quality dataset characteristics and data quality.
- Target-label consistency and potential target leakage.
- Missing data and feature retention.
- Model comparison and validation performance.
- Feature selection and model improvement.
- Chronological test performance.
- Generalization to cities not represented in the training data.
- The limitations of transferring a model across different datasets.

The emphasis is on evaluating the reliability and generalization of the model, not just its overall accuracy.

---

## Dataset

**Dataset:** City Hour Air Quality Dataset (India)

The dataset contains hourly air quality observations collected across multiple Indian cities.

| Property | Details |
|---|---|
| Original observations | 707,875 |
| Original columns | 16 |
| Number of cities | 26 |
| Time coverage | January 2015 – July 2020 |
| Target variable | `AQI_Bucket` |
| Final labelled observations | 578,795 |
| Processed dataset dimensions | 578,795 × 14 |

The target variable, `AQI_Bucket`, represents the air quality category associated with each observation.

### Dataset Features

The final model uses nine pollutant measurements:

| Feature | Description |
|---|---|
| PM2.5 | Fine particulate matter |
| PM10 | Coarse particulate matter |
| NO2 | Nitrogen dioxide |
| NOx | Nitrogen oxides |
| NH3 | Ammonia |
| CO | Carbon monoxide |
| SO2 | Sulfur dioxide |
| O3 | Ozone |
| Benzene | Benzene concentration |

The numerical AQI column was excluded from the predictive features to prevent target leakage.

---

## Data Preprocessing

Data preparation was conducted before model development to improve consistency and ensure that the model was trained using appropriate input features.

The workflow included:

- Dataset exploration and structural inspection.
- Data quality assessment.
- Target-label auditing.
- Missing-value analysis.
- Feature retention and selection.
- Numerical preprocessing and imputation.
- Exclusion of the numerical AQI column to prevent target leakage.

The final processed dataset contains **578,795 observations and 14 columns**.

The project maintains a distinction between the original datasets and the cleaned, imputed dataset.

---

## Research Methodology

### Chronological Data Splitting

Instead of randomly splitting individual observations, the project uses chronological splitting to evaluate performance on later observations.

The first 80% of unique timestamps were allocated to development, while the final 20% were reserved for testing.

The development data was further divided chronologically into training and validation sets.

| Dataset | Observations |
|---|---:|
| Training | 242,225 |
| Validation | 130,370 |
| Test | 206,200 |
| **Total** | **578,795** |

The test set remained untouched during model selection, feature selection, and hyperparameter tuning.

This approach provides a more realistic evaluation of performance on future observations.

---

## Model Development

Multiple model configurations were evaluated using validation data.

The development process included comparing model performance, examining classification metrics, and investigating whether removing a feature could improve validation results.

### Feature Selection

The initial baseline configuration used ten features.

During feature-selection experiments, `NO` was removed because the resulting nine-feature configuration improved all three validation metrics.

### Validation Results

| Metric | Baseline (10 features) | Improved (9 features) | Improvement |
|---|---:|---:|---:|
| Accuracy | 0.5954 | 0.5991 | +0.0037 |
| Macro F1 | 0.5544 | 0.5589 | +0.0045 |
| Weighted F1 | 0.5998 | 0.6032 | +0.0034 |

The final configuration achieved improvements of:

- 0.37 percentage points in accuracy.
- 0.45 percentage points in macro F1.
- 0.34 percentage points in weighted F1.

The nine-feature configuration was selected for final model development.

### Final Model Configuration

**Algorithm:** Balanced Random Forest Classifier

The final model uses the following hyperparameters:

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

Class weighting was used to account for differences in class distribution during model training.

The final model was frozen before evaluation on the chronological test set.

---

## Final Model Evaluation

The final model was evaluated using the untouched chronological test set containing 206,200 observations.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | **0.6232 (62.32%)** |
| Macro F1 | **0.5785 (57.85%)** |
| Weighted F1 | **0.6255 (62.55%)** |

### Classification Report

| AQI Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Good | 0.50 | 0.81 | 0.62 | 23,799 |
| Moderate | 0.67 | 0.57 | 0.62 | 65,537 |
| Poor | 0.37 | 0.44 | 0.40 | 15,205 |
| Satisfactory | 0.72 | 0.66 | 0.69 | 87,237 |
| Severe | 0.62 | 0.68 | 0.65 | 4,459 |
| Very Poor | 0.52 | 0.47 | 0.50 | 9,963 |

The results demonstrate that the model achieves different levels of predictive performance across AQI categories. In particular, the classification of less frequent categories remains more challenging.

---

## Geographic Generalization

An additional experiment investigated whether the final model could generalize to cities that were not represented in its training data.

The training data contained observations from 18 cities, while the chronological test set contained observations from all 26 cities.

Eight cities were unseen during training:

- Aizawl
- Bhopal
- Chandigarh
- Coimbatore
- Ernakulam
- Guwahati
- Kochi
- Shillong

### Seen vs. Unseen City Performance

| Metric | Seen Cities | Unseen Cities |
|---|---:|---:|
| Test observations | 161,075 | 45,125 |
| Accuracy | 0.6192 | 0.6373 |
| Macro F1 | 0.5762 | 0.4749 |
| Weighted F1 | 0.6246 | 0.6336 |

Although accuracy was higher on unseen cities, macro F1 decreased considerably.

This indicates that overall accuracy alone does not adequately describe geographic generalization. The model struggled more with balanced classification across AQI categories in cities it had not encountered during training.

### Unseen City Classification Report

| AQI Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Good | 0.65 | 0.83 | 0.73 | 9,679 |
| Moderate | 0.58 | 0.53 | 0.56 | 11,655 |
| Poor | 0.36 | 0.36 | 0.36 | 2,373 |
| Satisfactory | 0.71 | 0.66 | 0.68 | 19,728 |
| Severe | 0.09 | 0.12 | 0.11 | 82 |
| Very Poor | 0.46 | 0.38 | 0.41 | 1,608 |

### Individual Unseen City Performance

| City | Observations | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Aizawl | 2,528 | 0.7777 | 0.2915 |
| Coimbatore | 7,610 | 0.7024 | 0.4403 |
| Shillong | 4,762 | 0.7003 | 0.3773 |
| Ernakulam | 3,354 | 0.6521 | 0.2369 |
| Chandigarh | 7,081 | 0.6478 | 0.4618 |
| Bhopal | 6,587 | 0.6364 | 0.4132 |
| Kochi | 3,719 | 0.6160 | 0.3194 |
| Guwahati | 9,484 | 0.5121 | 0.4090 |

### Geographic Generalization Findings

The experiment demonstrates that geographic generalization is not uniform across cities.

Some unseen cities achieved relatively high accuracy, but their macro F1 scores reveal weaker performance across individual AQI categories.

The difference between accuracy and macro F1 highlights the importance of evaluating class-wise performance, especially when class distributions differ between locations.

These findings suggest that additional geographically diverse training data and further validation are necessary before deploying the model across new regions.

---

## External Dataset Investigation

An additional Pakistani air-quality dataset associated with Ahsan Neural was investigated as a potential external validation source.

The dataset contained approximately:

- 21,840 observations.
- 10 cities.
- Three months of data.

However, the investigation raised concerns about its target-label construction. The labels appeared to be primarily derived from PM2.5 thresholds.

Near-perfect PM2.5-based results suggested that the dataset did not provide sufficient independent evidence for validating a multi-pollutant AQI classification model.

Consequently, this dataset was not accepted as valid external validation.

**Important:** The final model has not been validated on Pakistani air-quality data. The geographic generalization experiment reported above uses unseen cities within the original Indian dataset.

---

## Research Notebooks

The research workflow is documented through six Jupyter notebooks.

| Notebook | Description |
|---|---|
| `01_dataset_exploration.ipynb` | Initial exploration of the dataset, its structure, observations, variables, cities, and time coverage. |
| `02_data_quality_analysis.ipynb` | Investigation of data quality, missing values, consistency, and potential dataset issues. |
| `03_target_audit_preprocessing.ipynb` | Target-label examination, preprocessing decisions, and target-leakage investigation. |
| `04_missingness_and_feature_retention.ipynb` | Missing-data analysis and feature-retention decisions. |
| `05_model_comparison_and_evaluation.ipynb` | Model comparison, validation evaluation, feature selection, and model development. |
| `06_final_model_evaluation.ipynb` | Final frozen model evaluation, chronological test results, class-wise performance, and geographic generalization analysis. |

The notebooks provide a record of the experimental process and the decisions behind the final model.

---

## Streamlit Application

The project includes an interactive Streamlit application that allows users to generate air quality predictions using the trained model.

### Application Features

**1. Manual Prediction**

- Enter pollutant measurements through an interactive interface.
- Validate the provided measurements.
- Generate an air quality classification.
- View the predicted AQI category and confidence information.

**2. Batch CSV Prediction**

- Upload a CSV file containing pollutant measurements.
- Automatically recognize supported feature names and aliases.
- Validate the uploaded dataset.
- Handle missing and non-numeric measurements through the preprocessing pipeline.
- Generate predictions for usable observations.
- View prediction results and category distribution.
- Review an overall batch prediction conclusion.
- Download the resulting predictions as a CSV file.
- Process another CSV file without restarting the application.

**3. Input Validation**

The application includes data-ingestion checks for:

- Missing required pollutant features.
- Unsupported columns.
- Duplicate feature aliases.
- Non-numeric measurements.
- Missing values.
- Negative measurements.
- Infinite values.
- Empty or unusable input files.

Non-numeric and missing measurements are converted into missing values for imputation. Negative and infinite measurements are rejected.

**4. Model Integration**

The Streamlit application uses the existing prediction pipeline in `src/models/predict.py` and the saved model artifacts.

The application does not retrain the model when users generate predictions.

---

## Project Structure

```text
air-quality-classification/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── city_day.csv
│   │   ├── city_hour.csv
│   │   ├── stations.csv
│   │   ├── station_day.csv
│   │   ├── station_hour.csv
│   │   └── pakistan_air_quality_final_clean_v2.csv
│   │
│   └── processed/
│       ├── air_quality_india_cleaned_imputed.csv
│       └── README.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_quality_analysis.ipynb
│   ├── 03_target_audit_preprocessing.ipynb
│   ├── 04_missingness_and_feature_retention.ipynb
│   ├── 05_model_comparison_and_evaluation.ipynb
│   ├── 06_final_model_evaluation.ipynb
│   │
│   └── models/
│       ├── median_imputer.joblib
│       └── random_forest_final.joblib
│
├── findings/
│   ├── w7d1.md
│   ├── week4day1.md
│   ├── week4day2.md
│   ├── week5day1.md
│   ├── week5day2.md
│   ├── week6day1.md
│   └── week6day2.md
│
├── models/
│   ├── median_imputer.joblib
│   ├── model_metadata.json
│   └── random_forest_final.joblib
│
├── src/
│   ├── data/
│   │   └── ingestion.py
│   │
│   ├── features/
│   │   └── build_features.py
│   │
│   └── models/
│       ├── evaluate.py
│       ├── predict.py
│       └── train.py
│
├── tests/
│   └── test_ingestion.py
│
└── ui/
    ├── constants.py
    ├── styles.py
    │
    ├── components/
    │   ├── batch_prediction.py
    │   ├── common.py
    │   └── manual_prediction.py
    │
    └── pages/
        ├── about.py
        └── home.py
```

*Generated files, virtual environments, and cache directories are omitted from this simplified structure.*

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Research and experimentation |
| Joblib | Model and imputer serialization |
| Streamlit | Interactive web application |
| Pytest | Automated testing |

---

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Fatimaaasaleem/air-quality-classification.git
```

### 2. Navigate to the Project Directory

```bash
cd air-quality-classification
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

---

## Running Tests

The project includes automated tests for the data-ingestion pipeline.

Run the test suite from the project root:

```bash
python -m pytest -v
```

The current ingestion test suite has passed:

**14 passed, 0 failed.**

---

## Limitations

Despite achieving measurable predictive performance, several limitations remain:

- The model was developed using Indian air-quality observations and has not been independently validated on Pakistani air-quality data.
- Geographic generalization is inconsistent across unseen cities.
- Class-wise performance varies, particularly for less frequent AQI categories.
- The Severe category has very limited support in the unseen-city evaluation.
- Accuracy alone does not capture the differences in class-wise predictive performance.
- The model's predictions depend on the quality and representativeness of the supplied pollutant measurements.
- Further validation using independently labelled datasets from different geographic regions is required.

---

## Conclusion

This project developed a machine learning-based air quality classification system using a Balanced Random Forest classifier and nine pollutant features.

The final model achieved:

- **62.32% accuracy**
- **57.85% macro F1**
- **62.55% weighted F1**

More importantly, the geographic generalization experiment revealed a meaningful difference between overall accuracy and class-wise performance on unseen cities. Although unseen-city accuracy was 63.73%, macro F1 decreased to 47.49%.

This demonstrates why evaluating machine learning systems through chronological and geographic generalization experiments is important.

The completed Streamlit application provides an accessible interface for manual and batch predictions, supported by input validation and the saved final model.

The project therefore combines machine learning experimentation, model evaluation, generalization analysis, and practical application development.

---

**Repository:** [Fatimaaasaleem/air-quality-classification](https://github.com/Fatimaaasaleem/air-quality-classification)