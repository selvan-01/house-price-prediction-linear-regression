# ============================================================
# 🏡 House Price Prediction using Linear Regression
# 📌 Single Variable Model (Area -> Price)
# ============================================================

# ==========================
# 📚 Import Required Libraries
# ==========================
import pandas as pd                     # For data handling
import matplotlib.pyplot as plt        # For data visualization
from sklearn.linear_model import LinearRegression  # ML model

# ==========================
# 📂 Upload Dataset (Google Colab)
# ==========================
from google.colab import files
uploaded = files.upload()

# ==========================
# 📊 Load Dataset
# ==========================
# Ensure your dataset file name is 'dataset.csv'
dataset = pd.read_csv('dataset.csv')

# ==========================
# 🔍 Basic Data Exploration
# ==========================
print("Dataset Shape:", dataset.shape)      # Rows & Columns
print("\nFirst 5 Rows:\n", dataset.head())  # Preview data

# ==========================
# 📈 Visualize Dataset
# ==========================
plt.xlabel('Area (Sq.Ft)')
plt.ylabel('Price')
plt.title('Area vs Price')
plt.scatter(dataset['area'], dataset['price'], color='red', marker='*')
plt.show()

# ==========================
# 🔀 Split Dataset into Features (X) and Target (Y)
# ==========================
# X → Input feature (Area)
# Y → Output target (Price)

X = dataset[['area']]   # Independent variable
Y = dataset['price']    # Dependent variable

# ==========================
# 🤖 Train Linear Regression Model
# ==========================
model = LinearRegression()
model.fit(X, Y)

# ==========================
# 🔮 Predict House Price
# ==========================
# Example: Predict price for 40,000 sq.ft

x = 40000
LandArea = [[x]]   # Input must be 2D array

predicted_price = model.predict(LandArea)
print(f"\nPredicted Price for {x} sq.ft: {predicted_price[0]}")

# ==========================
# 📐 Model Parameters (Theory Check)
# Equation: Y = mX + b
# ==========================

# m → Coefficient (slope)
m = model.coef_
print("\nCoefficient (m):", m)

# b → Intercept
b = model.intercept_
print("Intercept (b):", b)

# ==========================
# 🧮 Manual Calculation
# ==========================
# Verify prediction using formula Y = mX + b

y = m * x + b
print(f"\n[Manual Calculation] Price for {x} sq.ft: {y[0]}")

# ==========================
# ✅ End of Program
# ==========================