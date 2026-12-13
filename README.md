# Student Final Grade Prediction System

A machine learning application that predicts students' final academic grades using demographic, academic, family, and behavioural information.

## Project Overview

This project uses the UCI Student Performance dataset to develop a regression-based system for predicting students' final grades (G3).

Three prediction scenarios were investigated based on the availability of previous academic grades:

- **Model B:** Predicts G3 without G1 and G2.
- **Model A:** Predicts G3 using G1.
- **Model C:** Predicts G3 using both G1 and G2.

The project explores how access to previous academic performance affects prediction accuracy.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Machine Learning Workflow

1. Exploratory Data Analysis (EDA)
2. Data preprocessing
3. Categorical feature encoding using One-Hot Encoding
4. Model training using Linear Regression and Random Forest Regression
5. Hyperparameter tuning using GridSearchCV
6. Model evaluation using MAE, RMSE and R²
7. Model serialization using Joblib
8. Deployment through Streamlit

## Model Evaluation

Reported Random Forest results:

| Prediction Model | Available Grades | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Model B | None | 2.998 | 3.795 | 0.298 |
| Model A | G1 | 1.633 | 2.378 | 0.724 |
| Model C | G1 and G2 | 1.192 | 1.996 | 0.806 |

The results indicate that including previous academic grades improves prediction performance.

## Streamlit Application

The application currently deploys **Model C**.

Users enter student information, including demographic details, educational background, behavioural factors, absences, and previous period grades (G1 and G2).

The application returns a predicted final grade (G3) on a scale of 0–20.

## Project Structure

```text
student-performance-early-warning/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── student_data.csv
│
├── models/
│   ├── model_A.pkl
│   ├── model_B.pkl
│   ├── model_C.pkl
│   ├── preprocessor_A.pkl
│   ├── preprocessor_B.pkl
│   └── preprocessor_C.pkl
│
└── notebooks/
    ├── 01_eda_and_modeling.ipynb
    └── 02_app.ipynb
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Limitations

- The dataset contains 395 student records.
- Model evaluation is based on a single train-test split.
- Prediction performance varies depending on the availability of previous grades.
- Feature importance indicates predictive relationships, not causation.
- The model predicts a continuous final grade rather than classifying students as pass or fail.

## Future Improvements

- Add Model A and Model B prediction options to the application.
- Improve the user interface.
- Implement cross-validation for more robust evaluation.
- Explore additional datasets.
- Deploy the application online.