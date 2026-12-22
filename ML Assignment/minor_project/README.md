# Code Plagiarism Detector (Minor Project)

Finds copied Python solutions in coding contests, even after variables are renamed,
dead code is added, functions are reordered or the code is reformatted.

## Files

| File | What it is |
|---|---|
| `plagiarism_detector.py` | The engine: token match + AST structure match -> final score |
| `app.py` | The web page (frontend) built with Streamlit |
| `sample_submissions/` | Demo programs (two problems, with some copies) |
| `requirements.txt` | Libraries to install |

## How to run (Windows)

1. Extract the zip. Open the extracted folder in VS Code (File -> Open Folder).
2. Open the terminal in VS Code and type:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Your browser opens the app automatically. If not, open http://localhost:8501
4. Choose **Use sample files** to see a demo, or **Upload my .py files** to test your own.

Quick check without the web page: `python plagiarism_detector.py`

## How it scores

- **Token match:** comments/spaces removed, every variable name -> `ID`, compare 4-token groups.
- **Structure match:** compare the program's AST (loops, ifs, functions), ignoring names.
- **Final** = 0.4 x token + 0.6 x structure. >= 70% HIGH, >= 50% MEDIUM, else LOW.

A high score means "a human should check this", not proof of cheating.

## Limits

Python only. Tuned on a very small sample set, so re-tune the thresholds on real contest data.
