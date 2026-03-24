# ============================================================
# 🏡 House Price Prediction Web App (Streamlit)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ==========================
# 🎨 Page Configuration
# ==========================
st.set_page_config(page_title="House Price Predictor", layout="centered")

# ==========================
# 🏷️ Title & Description
# ==========================
st.title("🏡 House Price Prediction")
st.markdown("Predict house prices based on **land area (sq.ft)** using Machine Learning.")

# ==========================
# 📂 Load Dataset
# ==========================
@st.cache_data
def load_data():
    data = pd.read_csv("dataset.csv")
    return data

dataset = load_data()

# ==========================
# 🔍 Show Dataset
# ==========================
st.subheader("📊 Dataset Preview")
st.dataframe(dataset.head())

# ==========================
# 📈 Visualization
# ==========================
st.subheader("📈 Area vs Price")
fig, ax = plt.subplots()
ax.scatter(dataset['area'], dataset['price'])
ax.set_xlabel("Area (Sq.Ft)")
ax.set_ylabel("Price")
st.pyplot(fig)

# ==========================
# 🔀 Split Data
# ==========================
X = dataset[['area']]
Y = dataset['price']

# ==========================
# 🤖 Train Model
# ==========================
model = LinearRegression()
model.fit(X, Y)

# ==========================
# 🎛️ User Input
# ==========================
st.subheader("🎯 Enter Area to Predict Price")

area_input = st.number_input("Enter Area (Sq.Ft)", min_value=100.0, step=100.0)

# ==========================
# 🔮 Prediction
# ==========================
if st.button("Predict Price 💰"):
    prediction = model.predict([[area_input]])
    st.success(f"🏠 Estimated Price: ₹ {prediction[0]:,.2f}")

# ==========================
# 📐 Model Info
# ==========================
st.subheader("📐 Model Details")

st.write(f"Coefficient (m): {model.coef_[0]}")
st.write(f"Intercept (b): {model.intercept_}")

st.markdown("### 📊 Formula")
st.latex("Price = m \\times Area + b")

# ==========================
# ✅ Footer
# ==========================
st.markdown("---")
st.markdown("🚀 Built with Streamlit & Scikit-learn")