# Machine Learning-Based Air Quality Classification System

A machine learning-powered application that predicts air quality categories from pollutant measurements using a trained Random Forest classifier. The system provides individual predictions, batch CSV processing, prediction confidence, and data validation through an interactive Streamlit interface.

## Overview

Air pollution is a major environmental concern, and monitoring pollutant concentrations can help identify potential air quality risks.

This project uses historical air quality data from India to develop a classification model that predicts the corresponding AQI category based on pollutant measurements.

The project also explores an important research question:

**How well do machine learning models generalize across different cities, time periods, and datasets?**

## Features

### 1. Manual Prediction
- Enter pollutant measurements through an interactive form.
- Predict the corresponding AQI category.
- View prediction confidence.
- Receive an interpretation of the predicted category.

### 2. Batch CSV Prediction
- Upload CSV files containing pollutant measurements.
- Process multiple records in one operation.
- View individual predictions and confidence scores.
- Get an overall assessment of the uploaded dataset.
- View the distribution of predicted AQI categories.
- Download prediction results as a CSV file.

### 3. Data Validation and Handling
- Recognizes supported pollutant column aliases.
- Identifies unsupported and missing features.
- Handles missing measurements using a saved median imputer.
- Converts non-numeric values into missing values and reports them.
- Rejects negative and infinite pollutant measurements.
- Identifies completely empty rows and excludes them from prediction.

### 4. Interactive Interface
- Streamlit-based web application.
- Manual and batch prediction workflows.
- Project information and model details.
- Responsive interface with a forest-green visual theme.

## Technologies Used

- **Python** — Core programming language
- **Pandas** — Data manipulation and processing
- **NumPy** — Numerical operations
- **Scikit-learn** — Machine learning and preprocessing
- **Random Forest Classifier** — Final classification model
- **Streamlit** — Interactive web application
- **Joblib** — Saving and loading trained model artifacts
- **Pytest** — Automated testing

## Dataset

The project uses the historical Indian air quality dataset compiled by Rohan Rao.

- Original dataset: `city_hour.csv`
- Original records: 707,875
- Cities represented: 26
- Time period: January 2015 – July 2020
- Processed dataset: 578,795 records and 14 columns

The classification target is `AQI_Bucket`.

### Model Features

The model uses nine pollutant measurements:

| Feature | Description |
|---|---|
| PM2.5 | Fine particulate matter |
| PM10 | Particulate matter |
| NO2 | Nitrogen dioxide |
| NOx | Nitrogen oxides |
| NH3 | Ammonia |
| CO | Carbon monoxide |
| SO2 | Sulphur dioxide |
| O3 | Ozone |
| Benzene | Volatile organic compound |

The AQI numerical value is excluded from the model features to avoid target leakage.

## Machine Learning Model

The final selected model is a tuned Random Forest Classifier.

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of estimators | 200 |
| Maximum depth | 10 |
| Minimum samples per leaf | 5 |
| Minimum samples split | 10 |
| Maximum features | sqrt |
| Class weighting | Balanced |
| Random state | 42 |

### Model Evaluation

The selected model achieved the following validation results:

| Metric | Score |
|---|---:|
| Accuracy | 59.54% |
| Macro F1-score | 55.44% |

These results represent the evaluated validation setup and should not be interpreted as proof of generalization to unseen cities or external datasets.

## Project Structure

```text
air-quality-classification/
│
├── app.py
│
├── ui/
│   ├── components/
│   │   ├── common.py
│   │   ├── manual_prediction.py
│   │   └── batch_prediction.py
│   │
│   ├── pages/
│   │   ├── home.py
│   │   └── about.py
│   │
│   ├── constants.py
│   └── styles.py
│
├── src/
│   ├── data/
│   │   └── ingestion.py
│   │
│   └── models/
│       └── predict.py
│
├── models/
│   ├── random_forest_final.joblib
│   └── median_imputer.joblib
│
├── tests/
│   └── test_ingestion.py
│
├── data/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Fatimaaasaleem/air-quality-classification.git
```

### 2. Navigate to the project directory

```bash
cd air-quality-classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Running Tests

Run the automated test suite from the project root:

```bash
python -m pytest -v
```

The ingestion test suite currently contains 14 tests covering valid CSV ingestion, column aliases, missing values, invalid measurements, duplicate columns, and other validation scenarios.

## Model Artifacts

The application requires the following trained artifacts:

- `models/random_forest_final.joblib`
- `models/median_imputer.joblib`

The model predicts AQI categories, while the saved median imputer handles missing pollutant measurements using statistics learned during training.

## Project Status

The Streamlit application, manual prediction workflow, batch prediction workflow, and CSV ingestion tests have been implemented and tested.

Further research and evaluation are focused on understanding the generalization capabilities and limitations of machine learning-based air quality classification across different datasets and environments.

## Author

**Fatima Saleem**

BS Computer Science  
Internship Project
