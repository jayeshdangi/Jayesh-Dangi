"""
Student Placement Predictor
Inputs: CGPA, Skills, Internships, Projects, Aptitude Score
Uses a synthetic dataset (generated below) since no real data is available.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

rng = np.random.default_rng(42)
N = 1000

# ---------- 1. Generate synthetic dataset ----------
cgpa = np.clip(rng.normal(7.3, 1.0, N), 4.5, 10).round(2)
skills = np.clip(rng.poisson(4, N), 0, 10)          # number of relevant skills
internships = np.clip(rng.poisson(1, N), 0, 4)
projects = np.clip(rng.poisson(2, N), 0, 8)
aptitude = np.clip(rng.normal(65, 15, N), 20, 100).round(1)

# Hidden "true" placement logic + noise
score = (
    0.30 * (cgpa - 4.5) / 5.5
    + 0.20 * skills / 10
    + 0.20 * internships / 4
    + 0.15 * projects / 8
    + 0.15 * (aptitude - 20) / 80
)
score += rng.normal(0, 0.05, N)
placed = (score > np.median(score)).astype(int)

df = pd.DataFrame({
    "cgpa": cgpa, "skills": skills, "internships": internships,
    "projects": projects, "aptitude": aptitude, "placed": placed,
})
df.to_csv("student_placement_dataset.csv", index=False)
print("Dataset saved: student_placement_dataset.csv", df.shape)

# ---------- 2. Train model ----------
features = ["cgpa", "skills", "internships", "projects", "aptitude"]
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["placed"], test_size=0.2, random_state=42, stratify=df["placed"]
)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, pred):.2%}")
print(classification_report(y_test, pred, target_names=["Not Placed", "Placed"]))

print("Feature importance:")
for f, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:<12} {imp:.2f}")


# ---------- 3. Predict for a new student ----------
def predict_student(cgpa, skills, internships, projects, aptitude):
    row = pd.DataFrame([[cgpa, skills, internships, projects, aptitude]], columns=features)
    prob = model.predict_proba(row)[0][1]
    label = "Likely Placed" if prob >= 0.5 else "Needs Improvement"
    return f"{label} (placement probability: {prob:.0%})"


print("\nExample predictions:")
print("Strong student :", predict_student(8.8, 7, 2, 4, 85))
print("Average student:", predict_student(7.2, 4, 1, 2, 65))
print("Weak student   :", predict_student(5.8, 1, 0, 0, 45))

# Interactive mode
if __name__ == "__main__":
    print("\n--- Enter your details ---")
    try:
        c = float(input("CGPA (0-10): "))
        s = int(input("Number of skills: "))
        i = int(input("Number of internships: "))
        p = int(input("Number of projects: "))
        a = float(input("Aptitude score (0-100): "))
        print(predict_student(c, s, i, p, a))
    except (ValueError, EOFError):
        print("Skipped interactive input.")
