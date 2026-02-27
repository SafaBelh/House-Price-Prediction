"""
🏠 House Price Prediction using XGBoost

## Objective
Build a Machine Learning regression model that predicts house prices 
based on housing features.

This is a Regression problem because:
- The target variable (price) is continuous.

## Dataset
California Housing Dataset:
- 8 numerical features (median income, house age, rooms, etc.)
- 1 target column (median house value)

## Algorithm Used
XGBoost Regressor (Gradient Boosting Algorithm)
"""

# ===============================
# 1. Import Required Libraries 📚
# ===============================

# Numerical operations
import numpy as np

# Data manipulation
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset
from sklearn.datasets import fetch_california_housing

# Train-test split
from sklearn.model_selection import train_test_split

# Model
from xgboost import XGBRegressor

# Evaluation metrics
from sklearn import metrics


# ===============================
# 2. Load Dataset 📥
# ===============================

# Load California Housing dataset
house_price_dataset = fetch_california_housing()

# Convert to Pandas DataFrame
house_price_dataframe = pd.DataFrame(
    house_price_dataset.data,
    columns=house_price_dataset.feature_names
)

# Convert target to realistic dollar values
house_price_dataframe['price'] = house_price_dataset.target * 100000

# Display first 5 rows
print(house_price_dataframe.head())


# ===============================
# 3. Exploratory Data Analysis 🔍
# ===============================

# Dataset shape
print("\nDataset Shape:", house_price_dataframe.shape)

# Check for missing values
print("\nMissing values per column:")
print(house_price_dataframe.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(house_price_dataframe.describe())


# Correlation Heatmap
correlation = house_price_dataframe.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation,
    cbar=True,
    square=True,
    fmt='.2f',
    annot=True,
    annot_kws={'size':8},
    cmap='Blues'
)
plt.title("Feature Correlation Heatmap 🏘️")
plt.show()


# ====================================
# 4. Separate Features and Target 🎯
# ====================================

X = house_price_dataframe.drop(['price'], axis=1)
Y = house_price_dataframe['price']

print("\nFeature Shape:", X.shape)
print("Target Shape:", Y.shape)


# =========================
# 5. Train-Test Split ✂️
# =========================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# =======================
# 6. Model Training 🖥️
# =======================

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)

model.fit(X_train, Y_train)

print("\nModel training completed ✅")


# ==========================
# 7. Model Evaluation 📊
# ==========================

# Training evaluation
training_prediction = model.predict(X_train)

r2_train = metrics.r2_score(Y_train, training_prediction)
mae_train = metrics.mean_absolute_error(Y_train, training_prediction)
rmse_train = np.sqrt(metrics.mean_squared_error(Y_train, training_prediction))

print("\n🔹 Training Performance")
print("R² Score:", r2_train)
print("MAE:", mae_train)
print("RMSE:", rmse_train)


# Test evaluation
test_prediction = model.predict(X_test)

r2_test = metrics.r2_score(Y_test, test_prediction)
mae_test = metrics.mean_absolute_error(Y_test, test_prediction)
rmse_test = np.sqrt(metrics.mean_squared_error(Y_test, test_prediction))

print("\n🔹 Test Performance")
print("R² Score:", r2_test)
print("MAE:", mae_test)
print("RMSE:", rmse_test)


# =======================
# 8. Visualization 📈
# =======================

# Actual vs Predicted Prices (Test Data)
plt.figure(figsize=(6,5))
plt.scatter(Y_test, test_prediction)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual Price vs Predicted Price 🏠")
plt.show()


# Feature Importance Plot
plt.figure(figsize=(8,6))
sns.barplot(
    x=model.feature_importances_,
    y=X.columns
)
plt.title("Feature Importance 📊")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()


# ============================
# 9. Predict New House Price 💰
# ============================

# Take first test example
input_data = X_test.iloc[0]

input_data_reshaped = np.asarray(input_data).reshape(1, -1)

prediction = model.predict(input_data_reshaped)

print("\nPredicted House Price: ${:,.2f}".format(prediction[0]))
print("Actual House Price:    ${:,.2f}".format(Y_test.iloc[0]))