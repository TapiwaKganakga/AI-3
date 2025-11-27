
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import joblib

os.makedirs('outputs', exist_ok=True)

data = load_iris(as_frame=True)
df = data.frame.copy()

np.random.seed(0)
mask = np.random.rand(len(df)) < 0.01
if mask.any():
    df.loc[mask, 'sepal length (cm)'] = np.nan

X = df.drop(columns=['target'])
y = df['target']

imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X_imputed, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)

print('Iris Decision Tree Results')
print('Accuracy:', acc)
print('Precision:', prec)
print('Recall:', rec)
print(classification_report(y_test, y_pred, target_names=data.target_names))

joblib.dump({'model': clf, 'imputer': imputer, 'label_encoder': le}, 'outputs/iris_dt_pipeline.joblib')
