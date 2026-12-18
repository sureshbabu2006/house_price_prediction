# House Price Prediction Using Multiple Linear Regression

## 1. Project Overview

This project predicts house prices using Multiple Linear Regression, a supervised machine learning algorithm.

The model estimates the price of a house based on five input features:
- Area in square feet
- Number of bedrooms
- Number of bathrooms
- Age of the house
- Distance from the city

The predicted house price is displayed in lakhs.

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## 3. Dataset Description

The dataset contains 120 house records and six columns.

| Column | Description |
|---|---|
| Area_sqft | House area in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Age_years | Age of the house |
| Distance_to_city_km | Distance from the city in kilometres |
| Price_lakhs | House price in lakhs |

**Target Variable:** `Price_lakhs`

**Input Features:** Area_sqft, Bedrooms, Bathrooms, Age_years, Distance_to_city_km.

## 4. Project Workflow

1. Load the house price dataset using Pandas.
2. Explore the dataset and understand its structure.
3. Check and handle missing values and duplicate records.
4. Clean the dataset.
5. Perform Exploratory Data Analysis (EDA).
6. Visualize relationships between features using Matplotlib.
7. Select input features and target variable.
8. Split the dataset into training and testing sets (80:20).
9. Train the Multiple Linear Regression model.
10. Predict house prices.
11. Evaluate model performance.

## 5. Machine Learning Algorithm

**Multiple Linear Regression**

Multiple Linear Regression predicts a dependent variable using two or more independent variables.

The model uses the `LinearRegression()` class from Scikit-learn.

## 6. Model Evaluation

The model performance is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

The evaluation results are displayed when the program runs.

## 7. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Python program

```bash
python main.py
```

### Step 3: Enter house details

Enter the requested house details when prompted. The model will predict the estimated house price in lakhs.

## 8. Visualizations

The project generates the following visualizations:

- House price distribution
- Area versus house price
- Feature correlation heatmap
- Actual versus predicted house prices

The images are saved in the `visualizations` folder.

## 9. Conclusion

This project demonstrates how Multiple Linear Regression can be used to predict house prices based on property characteristics. It includes data preprocessing, exploratory data analysis, model training, prediction, and performance evaluation.