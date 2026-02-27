# 🏠 California House Price Prediction with XGBoost 🚀

![Banner](images/banner.png)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]([YOUR_COLAB_LINK_HERE](https://colab.research.google.com/drive/1OOqwB0ssKaeU9QWzsnI_vTE8uutA87rV?usp=sharing))

---

## 📌 Project Overview

This project implements a **Regression Machine Learning Model** to predict **California house prices** based on housing characteristics.

Unlike classification problems, this model predicts a **continuous numerical value (house price in dollars)**.

By utilizing **XGBoost Regressor**, this project demonstrates how Gradient Boosting algorithms can achieve high performance in real-world regression tasks.

---

## 📊 Dataset Information

The model is trained on the **California Housing Dataset** (from Scikit-Learn):

* **Features:** 8 numerical input features:

  * Median Income
  * House Age
  * Average Rooms
  * Average Bedrooms
  * Population
  * Average Occupancy
  * Latitude
  * Longitude

* **Target Variable:** Median House Value (converted into realistic USD values).

* **Problem Type:** Supervised Learning → Regression

The dataset contains over **20,000 housing samples**, making it more realistic and modern compared to older housing datasets.

---

## ⚙️ Technologies & Libraries

* **Python 🐍**
* **NumPy (`numpy`)** – Numerical computations.
* **Pandas (`pandas`)** – Data manipulation and preprocessing.
* **Scikit-Learn (`scikit-learn`)** – Dataset loading, train-test splitting, evaluation metrics.
* **XGBoost (`xgboost`)** – Gradient Boosting Regression algorithm.
* **Matplotlib (`matplotlib`)** – Data visualization.
* **Seaborn (`seaborn`)** – Correlation heatmaps and feature importance visualization.

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/SafaBelh/California-House-Price-Prediction.git
cd California-House-Price-Prediction
```

### 2️⃣ Install Dependencies

It is recommended to use a virtual environment.

```bash
pip install -r requirements.txt
```

### 3️⃣ Execute the Model

```bash
python house_price_prediction.py
```

The script will:

* Train the XGBoost model
* Display evaluation metrics
* Show visualizations
* Predict a sample house price

---

## 📈 Model Performance

The model was evaluated using an 80/20 train-test split.

| Metric       |    Training Value    |    Testing Value      |
|--------------|:--------------------:|:---------------------:|
| **R² Score** | **0.8363**           | **0.8007**            |
| **MAE**      | **$32,448**          | **$34,558**           |
| **RMSE**     | **$46,778**          | **$51,099**           |

---

## 🧐 Understanding the Results

Even though the MAE may look large at first glance, these values are **normal and strong** for the California Housing Dataset.

---

## ✅ 1. Why does the scatter plot look messy?

The scatter plot appears noisy for several natural reasons:

### ✔️ Wide range of California house prices  
Values spread from **$0 → $500,000**, so scatter points naturally spread.

### ✔️ Built-in noise in the dataset  
The dataset is old and aggregated, with limited features → predictions cannot be perfectly sharp.

### ✔️ XGBoost cannot exceed the dataset’s price cap  
Many houses in the dataset are capped at **$500k**, causing the **vertical line at the 500k mark**.

📌 **This is a well-known characteristic of the dataset and NOT an error in your model.**

---

## ✅ 2. How to check if your model is actually good

Your model’s **R² ≈ 0.80** means:

- **1.0** = perfect
- **0.80** = explains **80% of price variance** → strong  
- For this dataset, **0.78–0.85** is considered **excellent**

Rating by R²:
- **< 0.50 → poor**
- **0.60–0.75 → average**
- **0.78–0.85 → excellent (your model)**

📌 Your model performs **very well** and generalizes properly.

---

## 📉 3. Why does MAE look high?

Because **house prices themselves are high**.

Let’s analyze:

- Average CA house price ≈ **$200,000**
- Your MAE ≈ **$32,000**

### 📌 Relative Error = 32,000 / 200,000 = **16%**

A ~15–20% error is **normal and acceptable** for real estate predictions using this dataset.

This proves:
- The model is **not bad**
- The MAE is **expected**
- The predictions are **realistic**

---

---

## 📊 Evaluation Metrics Explained

### 🔹 R² Score (Coefficient of Determination)

* Measures how well the model explains variance in house prices.
* **R² = 1** → Perfect prediction.
* **R² = 0** → Model explains nothing.
* Higher R² indicates better performance.

---

### 🔹 MAE (Mean Absolute Error)

* Measures the average absolute difference between actual and predicted prices.
* Expressed in dollars.
* Lower MAE = Better accuracy.

---

### 🔹 RMSE (Root Mean Squared Error)

* Penalizes larger prediction errors more heavily than MAE.
* Also expressed in dollars.
* Useful when large mistakes are especially undesirable.

---

## 🎓 Educational Notes & Concepts

### Why XGBoost?

XGBoost (Extreme Gradient Boosting) is an optimized implementation of **Gradient Boosted Decision Trees**.

It works by:

1. Building decision trees sequentially
2. Each new tree corrects the errors of the previous trees
3. Combining all trees to create a strong predictive model

### Advantages of XGBoost:

* High predictive power
* Handles non-linear relationships
* Built-in regularization (reduces overfitting)
* Fast and efficient
* Feature importance extraction

---

### Why Use `random_state=42`?

Setting `random_state` ensures:

* Reproducible results
* Consistent train-test split
* Reliable experimentation

---

### Why Convert Target to Dollar Values?

The original dataset provides house prices in units of **hundreds of thousands of dollars**.

Multiplying by 100,000 converts predictions into realistic USD values, making interpretation clearer.

---

## 📊 Visualizations Included

* Feature Correlation Heatmap
* Actual vs Predicted Price Scatter Plot
* Feature Importance Bar Plot

These visualizations help understand:

* Relationships between variables
* Model prediction behavior
* Most influential features

---

## 👩‍💻 Author

**Safa Belhouche**

© 2026 Safa Belhouche — All Rights Reserved

---

