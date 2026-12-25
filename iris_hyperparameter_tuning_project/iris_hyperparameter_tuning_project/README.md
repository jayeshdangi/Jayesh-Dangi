# Iris Hyperparameter Tuning Project

## What it does
An interactive Streamlit application that compares a default Random Forest classifier
with a tuned Random Forest using GridSearchCV and K-fold cross-validation.

## Run in Windows / Antigravity / VS Code

1. Extract the ZIP file.
2. Open the project folder in your editor.
3. Open the terminal in that folder.
4. (Recommended) Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

5. Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

6. Start the app:

```powershell
python -m streamlit run app.py
```

7. Streamlit will show a local address, usually `http://localhost:8501`.
   Open that address in your browser.

## Important notes
- Random Forest does not need StandardScaler, so scaling is omitted.
- GridSearchCV runs cross-validation on the training data only.
- The test set is held back for final evaluation.
- The number of model fits is:
  number of parameter combinations × number of CV folds.
