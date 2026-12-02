
# MC6106 - Machine Learning Assignment 2
# Question 1: Random Forest Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Import dataset
df = pd.read_csv("StudentsPerformance.csv")

print("Dataset Preview:")
print(df.head())
print("\nDataset Shape:", df.shape)

# 2. Create target variable
df["result"] = df["math score"].apply(
    lambda score: "Pass" if score >= 50 else "Fail"
)

# Identify input and target variables
X = df.drop(columns=["result", "math score"])
y = df["result"]

# Encode categorical input variables
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Train Random Forest classifier
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
model.fit(X_train, y_train)

# 5. Generate predictions
y_pred = model.predict(X_test)

# 6. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=["Fail", "Pass"])

print("\nAccuracy Score:", round(accuracy * 100, 2), "%")
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Save prediction results
results = pd.DataFrame({
    "Actual Result": y_test.values,
    "Predicted Result": y_pred
})
results.to_csv("Random_Forest_Results.csv", index=False)

# Save performance metrics
metrics = pd.DataFrame({
    "Metric": ["Accuracy"],
    "Value": [accuracy]
})
metrics.to_csv("Random_Forest_Metrics.csv", index=False)

# Visualise confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.tight_layout()
plt.savefig("Random_Forest_Confusion_Matrix.png")
plt.show()

print("\nRandom Forest Classification Completed Successfully!")
