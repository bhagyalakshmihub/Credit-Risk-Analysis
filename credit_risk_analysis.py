import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

# Load dataset
data = pd.read_csv("data/credit_data.csv")

print(data.head())
print(data.info())
print(data.describe())

# Drop unnecessary column
data = data.drop("Unnamed: 0", axis=1)

# Handle missing values
data["Saving accounts"] = data["Saving accounts"].fillna("unknown")
data["Checking account"] = data["Checking account"].fillna("unknown")

# Create target variable (Risk)
data["Risk"] = np.where(
    (data["Credit amount"] > data["Credit amount"].median()) &
    (data["Duration"] > data["Duration"].median()),
    1,  # High Risk
    0   # Low Risk
)

# Split features and target
X = data.drop("Risk", axis=1)
y = data["Risk"]

# Encode categorical variables
X = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print("ROC-AUC Score:", roc_auc)
