
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


print("\nLoading Breast Cancer Dataset...\n")

cancer = load_breast_cancer()

df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n")
print(df.head())


print("\nDataset Information:\n")
print(df.info())

print("\nTarget Value Counts:")
print(df['target'].value_counts())


print("\nPerforming Exploratory Data Analysis...")

plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df)
plt.title("Cancer Distribution (0 = Malignant, 1 = Benign)")
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Samples:", X_train.shape)
print("Testing Samples:", X_test.shape)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


log_reg = LogisticRegression(max_iter=10000)
svm = SVC(probability=True)
rf = RandomForestClassifier(n_estimators=100, random_state=42)


print("\nTraining Models...\n")

log_reg.fit(X_train_scaled, y_train)
svm.fit(X_train_scaled, y_train)
rf.fit(X_train, y_train)  # RF does not need scaling


def evaluate_model(model, X_test, y_test, model_name):
    print(f"\n----- {model_name} Evaluation -----")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return accuracy


acc_lr = evaluate_model(log_reg, X_test_scaled, y_test, "Logistic Regression")
acc_svm = evaluate_model(svm, X_test_scaled, y_test, "Support Vector Machine")
acc_rf = evaluate_model(rf, X_test, y_test, "Random Forest")

print("\nCross Validation Scores:")

cv_lr = cross_val_score(log_reg, X_train_scaled, y_train, cv=5)
cv_svm = cross_val_score(svm, X_train_scaled, y_train, cv=5)
cv_rf = cross_val_score(rf, X_train, y_train, cv=5)

print("Logistic Regression CV Mean:", cv_lr.mean())
print("SVM CV Mean:", cv_svm.mean())
print("Random Forest CV Mean:", cv_rf.mean())


y_prob = log_reg.predict_proba(X_test_scaled)[:, 1]
roc_score = roc_auc_score(y_test, y_prob)

print("\nROC-AUC Score:", roc_score)

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


model_results = pd.DataFrame({
    'Model': ['Logistic Regression', 'SVM', 'Random Forest'],
    'Accuracy': [acc_lr, acc_svm, acc_rf]
})

print("\nModel Comparison:\n")
print(model_results)


joblib.dump(log_reg, "cancer_prediction_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and Scaler Saved Successfully!")

loaded_model = joblib.load("cancer_prediction_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")


sample_input = X_test.iloc[0].values.reshape(1, -1)
sample_input_scaled = loaded_scaler.transform(sample_input)

prediction = loaded_model.predict(sample_input_scaled)

print("\n--- New Patient Prediction ---")

if prediction[0] == 0:
    print("Result: Malignant (Cancer Detected)")
else:
    print("Result: Benign (No Cancer)")

print("\nCancer Prediction Project Execution Completed Successfully")
