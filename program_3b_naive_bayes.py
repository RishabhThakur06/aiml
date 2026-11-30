# Program 3b: Naive Bayes classifier - breast cancer dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_excel("/content/breast_cancer.xlsx")
df = df.iloc[:, :-1]
print("First 5 rows of the dataset:")
print(df.head())

x = df.iloc[:, 2:].values
y = df.diagnosis.values

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=500)

# Count of benign (B) and malignant (M) cases in the test set
labels, counts = np.unique(y_test, return_counts=True)
print("\nTest set case counts:", dict(zip(labels, counts)))

# Baseline model: always predict "B"
baseline_pred = ["B"] * len(y_train)
print("\n--- Baseline Model ---")
print("Baseline Accuracy:")
print(accuracy_score(y_train, baseline_pred))
print("\nBaseline Confusion Matrix:")
print(confusion_matrix(y_train, baseline_pred))
print("\nBaseline Classification Report:")
print(classification_report(y_train, baseline_pred, zero_division=0))

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(x_train, y_train)

print("\n--- Naive Bayes Model ---")
print("Training Accuracy:")
print(nb_model.score(x_train, y_train))
print("\nTesting Accuracy:")
print(nb_model.score(x_test, y_test))
print("\nTraining Confusion Matrix:")
print(confusion_matrix(y_train, nb_model.predict(x_train)))
print("\nTesting Confusion Matrix:")
print(confusion_matrix(y_test, nb_model.predict(x_test)))
print("\nTraining Classification Report:")
print(classification_report(y_train, nb_model.predict(x_train)))
print("\nTesting Classification Report:")
print(classification_report(y_test, nb_model.predict(x_test)))

# Change probability threshold to 0.25
pred = nb_model.predict_proba(x_train)[:, 1] > 0.25
test_pred = nb_model.predict_proba(x_test)[:, 1] > 0.25
print("\n--- Confusion Matrix with Probability Threshold = 0.25 ---")
print("\nTraining Confusion Matrix:")
print(confusion_matrix(y_train == 'M', pred))
print("\nTesting Confusion Matrix:")
print(confusion_matrix(y_test == 'M', test_pred))
