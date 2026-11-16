# COVID-19 Recovery Time Prediction Web Application

> **INT315 Machine Learning Project**  
> **Predicting COVID-19 Patient Recovery Durations using Apache Spark and Random Forest Regression**

---

## 📌 Project Overview

This repository hosts a clinical machine learning web application built with **Streamlit** and **Apache Spark MLlib**. The application serves a real, distributed **Random Forest Regression** model trained on **275,148 confirmed COVID-19 cases** from the National Health Institute of Colombia (INS) epidemiological registry.

The platform provides an end-to-end clinical workflow:
1. **Interactive Prognostic Estimator**: Takes 8 clinical and demographic patient features and runs them through the exact 11-stage fitted PySpark preprocessing pipeline to estimate days to recovery.
2. **Comprehensive Analytics Dashboard**: Explores model evaluation metrics (MAE: 4.7413 d, RMSE: 6.8322 d, R²: 0.2136), actual vs. predicted curves, residual scatter distributions, and cohort breakdowns by age group, region, gender, and transmission type.
3. **Model & Pipeline Deep Dive**: Details the mathematics of ensemble bagging, feature space scaling, and epidemiological limitations of public health datasets.

---

## 🏗️ Model Specifications & Performance

| Parameter | Specification |
| :--- | :--- |
| **Framework** | Apache Spark 4.2.0 / PySpark MLlib |
| **Model Type** | Random Forest Regressor (`RandomForestRegressionModel`) |
| **Number of Trees** | 30 trees |
| **Maximum Tree Depth** | 8 |
| **Data Partitioning** | 80% Training (220,118 rows) / 20% Testing (55,030 rows) |
| **Mean Absolute Error (MAE)** | **4.7413 days** (vs. Naive Baseline: 4.8814 days) |
| **Root Mean Squared Error (RMSE)** | **6.8322 days** (vs. Naive Baseline: 7.7032 days) |
| **Coefficient of Determination ($R^2$)** | **0.2136** |
| **Pipeline Vector Dimensionality** | 58 features (assembled & standardized) |
| **Target Variable** | `days_to_recovery` (truncated to 1–60 days) |

### 8 Model Input Features

1. `age_years` (Numeric: Float / Double) – Patient's age normalized to full years.
2. `symptom_to_diagnosis_days` (Numeric: Float / Double) – Days between symptom onset and clinical laboratory diagnosis.
3. `gender` (Categorical: `'f'`, `'m'`) – Biological sex.
4. `region` (Categorical: 36 Colombian departments / districts, e.g., `'BOGOTA'`, `'ANTIOQUIA'`, `'VALLE'`).
5. `contagion_type` (Categorical: `'comunitaria'`, `'relacionado'`, `'importado'`).
6. `ethnic_group` (Categorical: Codes `'6'` [General/None reported], `'5'` [Afro-Colombian], `'1'` [Indigenous], `'3'` [Rom], `'2'` [Raizal]).
7. `care_location` (Categorical: `'casa'`, `'unknown'`).
8. `severity` (Categorical: `'leve'`, `'unknown'`).

---

## 📁 Repository Structure

```
INT315_Project/
├── app.py                     # Streamlit application entry point
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation & setup instructions
├── src/
│   ├── model_service.py       # Isolated PySpark PipelineModel loader & inference service
│   ├── data_service.py        # Analytics data loader and caching service
│   ├── styles.py              # Healthcare dashboard CSS styles & theme
│   ├── 01_load_data.py        # Ingestion script
│   ├── 02_data_audit.py       # Dataset audit & missing value profiling
│   ├── 03_data_preprocessing.py # Clinical data cleaning & target definition
│   ├── 04_train_model.py      # Apache Spark MLlib 11-stage training script
│   └── 05_dashboard_data.py   # Aggregations generation for dashboard
├── views/
│   ├── home.py                # Home landing page with workflow explanation
│   ├── prediction.py          # Prediction input form & real-time inference
│   ├── dashboard.py           # Evaluation metrics & interactive Plotly charts
│   └── about.py               # Algorithmic and clinical documentation
├── data/
│   ├── gt2j-8ykr.csv          # Raw epidemiological registry dataset
│   ├── preprocessed_csv/      # Cleaned cohort CSV
│   ├── preprocessed_parquet/  # Cleaned cohort Parquet
│   ├── predictions/           # Model test set predictions
│   ├── dashboard/             # Dashboard aggregated CSVs
│   └── random_forest_model/   # Complete fitted PySpark PipelineModel
│       ├── metadata/          # PipelineModel metadata
│       └── stages/            # 11 fitted stages (00_Imputer to 10_RandomForest)
├── excel/                     # Dashboard reference aggregations
└── .hadoop/                   # Local Hadoop binaries (winutils.exe, hadoop.dll for Windows)
```

---

## 🚀 Setup & Execution Instructions

### Prerequisites
- **Python**: Version 3.10, 3.11, 3.12, or 3.14.
- **Java**: Java Development Kit (JDK) 11, 17, 21, or 23 installed and reachable.
- **System Memory**: Minimum 4 GB RAM recommended for local Spark execution.

### Step 1: Clone or Navigate to the Project Directory
```bash
cd D:\INT315_Project
```

### Step 2: Set Up Python Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Or on Windows (Command Prompt)
.\.venv\Scripts\activate.bat

# Or on Linux / macOS
source .venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application
```bash
streamlit run app.py
```

The application will start and open automatically in your browser at:
`http://localhost:8501`

---

## ☁️ Deploying to Streamlit Community Cloud

You can deploy this application for free to **Streamlit Community Cloud** (share.streamlit.io).

### Prerequisites for Cloud Deployment:
1. A [GitHub](https://github.com/) account.
2. A [Streamlit Community Cloud](https://share.streamlit.io/) account (sign in with your GitHub account).
3. The included `packages.txt` file (contains `default-jre-headless` so Streamlit Cloud's Linux container automatically installs Java for Apache Spark).

### Step-by-Step Cloud Deployment:

1. **Initialize Git and commit the project**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: COVID-19 Recovery Predictor Streamlit App"
   ```

2. **Push to a new GitHub repository**:
   - Create a new repository on [GitHub](https://github.com/new) (e.g. `covid19-recovery-prediction`).
   - Push your local code to GitHub:
     ```bash
     git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/covid19-recovery-prediction.git
     git branch -M main
     git push -u origin main
     ```

3. **Deploy on Streamlit Community Cloud**:
   - Visit [share.streamlit.io](https://share.streamlit.io/).
   - Click **"Create app"** (or **"New app"**).
   - Choose **"I already have an app"**.
   - Select your GitHub repository (`<YOUR_GITHUB_USERNAME>/covid19-recovery-prediction`).
   - Set **Branch** to `main`.
   - Set **Main file path** to `app.py`.
   - Click **"Deploy!"**.

Streamlit Cloud will automatically:
- Read `packages.txt` and install Java (`default-jre-headless`).
- Read `requirements.txt` and install Python packages (PySpark, Streamlit, Pandas, Plotly).
- Boot the application and provide you with a permanent public URL (e.g. `https://<your-app-name>.streamlit.app`).

---

## 🛡️ Medical & Educational Disclaimer

> **IMPORTANT**: This application and its machine learning pipeline were developed exclusively for **educational, academic, and research demonstration purposes** in the context of the INT315 Machine Learning course.
>
> It is **not** a clinical diagnostic instrument, prognostic device, or medical decision-support tool. It must **not** be used to direct patient care, triage, hospitalization discharge, or therapeutic decisions. True clinical recovery involves patient-specific variables (viral mutations, biomarker panels, oxygenation, and comorbidities) that are not present in public health surveillance data. Always seek the advice of licensed physicians for clinical conditions.
