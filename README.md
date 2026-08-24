# Placement Readiness Analyzer

An intermediate data science project that produces a transparent placement-readiness score, an experimental ML estimate, a skill breakdown and a personalized action plan.

## Important limitation

The bundled dataset is **synthetic demonstration data**. The model output proves the end-to-end ML workflow, but it is not a real hiring prediction. Replace `data/student_data.csv` with anonymous real survey data and retrain before interpreting the model statistically.

## Features

- Reproducible 800-row synthetic dataset
- Logistic Regression and Random Forest comparison
- Accuracy, precision, recall, F1 and ROC-AUC evaluation
- Transparent weighted readiness score
- Personalized recommendations
- Interactive Streamlit dashboard
- Polished responsive interface with grouped inputs, metric cards, tabs and skill bars
- Basic automated tests

## Run the project

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

## Replace the demonstration data

Keep the same CSV column names, replace the rows with anonymous real responses, and run `python train_model.py` again. Do not collect names, phone numbers, registration numbers or other unnecessary personal data.

## Suggested next improvements

- Add company-specific scoring profiles
- Collect real, consented data through a form
- Add cross-validation and hyperparameter tuning
- Explain model output with SHAP
- Store periodic assessments in SQLite
- Deploy on Streamlit Community Cloud
