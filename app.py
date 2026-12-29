import streamlit as st
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("Breast Cancer Prediction")
st.write("Machine Learning Model using Logistic Regression")

# Load dataset
data = load_breast_cancer()
x = data.data
y = data.target

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy * 100:.2f}%")

st.subheader("Confusion Matrix")
st.write(conf_matrix)

st.subheader("Classification Report")
report = classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
)
st.text(report)

st.subheader("Dataset Information")
col1, col2 = st.columns(2)
col1.metric("Total Records", len(data.data))
col2.metric("Total Features", len(data.feature_names))

st.write("**Classes:**", ", ".join(data.target_names))
