# Program 3a: Decision Tree classifier - breast cancer dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_excel('/content/breast_cancer.xlsx')
df = df.iloc[:, :-1]            # remove the last column
print("First 5 rows of the dataset:")
print(df.head())

x = df.iloc[:, 2:].values
y = df.diagnosis.values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)  # fixed seed so results repeat

# Count of benign (B) and malignant (M) cases in the test set
labels, counts = np.unique(y_test, return_counts=True)
print("\nTest set case counts:", dict(zip(labels, counts)))

dt_classifier = DecisionTreeClassifier()
dt_classifier.fit(x_train, y_train)
predictions = dt_classifier.predict(x_test)

print("\nTraining Accuracy Score:")
print(accuracy_score(y_train, dt_classifier.predict(x_train)))
print("\nTesting Accuracy Score:")
print(accuracy_score(y_test, predictions))
print("\nTraining Confusion Matrix:")
print(confusion_matrix(y_train, dt_classifier.predict(x_train)))
print("\nTesting Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
