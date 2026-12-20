import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load and split data BEFORE fitting models
x, y = load_breast_cancer(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model1 = DecisionTreeClassifier(max_depth=5, random_state=42)
model2 = RandomForestClassifier(max_depth=3, random_state=42)
model3 = LogisticRegression(max_iter=5000, random_state=42)

model1.fit(x_train, y_train)
model2.fit(x_train, y_train)
model3.fit(x_train, y_train)

def cascading_prediction(x):
    final_prediction=[]
    for sample in x:
        prob=model1.predict_proba([sample])
        if np.max(prob)>0.90:
            prediction=model1.predict([sample])[0]
        else:
            prediction=model2.predict([sample])[0]
        final_prediction.append(prediction)
    return final_prediction


def cascading(samples):
    result = []
    for sample in samples:
        prob1 = model1.predict_proba([sample])
        if np.max(prob1) >= 0.9:
            pred = model1.predict([sample])[0]
        else:
            prob2 = model2.predict_proba([sample])
            if np.max(prob2) > 0.85:
                pred = model2.predict([sample])[0]
            else:
                pred = model3.predict([sample])[0]
        result.append(pred)
    return result


if __name__ == "__main__":
    y_pred = cascading_prediction(x_test)
    accuracy = np.mean(y_test == y_pred)
    print(f"accuracy --- {accuracy:.4f}")
