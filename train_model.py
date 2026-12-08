import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report

# Read the dataset
data = pd.read_csv("Crop_recommendation.csv")

# Separate input and output
X = data.drop("label", axis=1)
y = data["label"]

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

# Train and compare models
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(name)
    print("Accuracy:", accuracy)
    print()

# Select and save the Random Forest model
best_model = models["Random Forest"]

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/crop_model.pkl")

print("Model saved successfully!")
