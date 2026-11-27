"""Train and save the student placement prediction model."""
from pathlib import Path
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
data = pd.read_csv(BASE_DIR / "students.csv")

features = ["CGPA", "Attendance", "Aptitude", "Technical_Skills"]
X = data[features]
y = data["Placement"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Model accuracy on demo test split: {accuracy_score(y_test, predictions):.2%}")
print(classification_report(y_test, predictions, zero_division=0))

with open(BASE_DIR / "model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved as model.pkl")
