
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------------------------
# 1. LOAD DATASET
# ---------------------------------

df = pd.read_csv("data/house_price_prediction_dataset.csv")

print("FIRST FIVE RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATA TYPES")
print(df.dtypes)


# ---------------------------------
# 2. DATA PREPROCESSING
# ---------------------------------

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Convert columns to numeric
columns = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Age_years",
    "Distance_to_city_km",
    "Price_lakhs"
]

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing values
df = df.dropna(subset=columns)

# Remove invalid values
df = df[
    (df["Area_sqft"] > 0) &
    (df["Bedrooms"] > 0) &
    (df["Bathrooms"] > 0) &
    (df["Age_years"] >= 0) &
    (df["Distance_to_city_km"] >= 0) &
    (df["Price_lakhs"] > 0)
]

# Save cleaned dataset
df.to_csv("data/cleaned_houses.csv", index=False)

print("\nCLEANED DATASET SHAPE")
print(df.shape)


# ---------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------

print("\nDESCRIPTIVE STATISTICS")
print(df.describe())

print("\nMEAN")
print(df.mean(numeric_only=True))

print("\nMEDIAN")
print(df.median(numeric_only=True))

print("\nSTANDARD DEVIATION")
print(df.std(numeric_only=True))


# ---------------------------------
# 4. DATA VISUALIZATION
# ---------------------------------

# Histogram
plt.figure(figsize=(8, 5))

plt.hist(df["Price_lakhs"], bins=15, edgecolor="black")

plt.title("House Price Distribution")
plt.xlabel("Price (Lakhs)")
plt.ylabel("Number of Houses")

plt.tight_layout()
plt.savefig("visualizations/price_distribution.png")
plt.show()


# Scatter plot
plt.figure(figsize=(8, 5))

plt.scatter(df["Area_sqft"], df["Price_lakhs"])

plt.title("Area vs House Price")
plt.xlabel("Area (Square Feet)")
plt.ylabel("Price (Lakhs)")

plt.tight_layout()
plt.savefig("visualizations/area_vs_price.png")
plt.show()


# Correlation heatmap
correlation = df.corr(numeric_only=True)

plt.figure(figsize=(9, 6))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(
            j, i,
            round(correlation.iloc[i, j], 2),
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.show()


# ---------------------------------
# 5. FEATURE SELECTION
# ---------------------------------

X = df[
    [
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_years",
        "Distance_to_city_km"
    ]
]

y = df["Price_lakhs"]


# ---------------------------------
# 6. TRAIN TEST SPLIT
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ---------------------------------
# 7. MODEL BUILDING
# ---------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")


# ---------------------------------
# 8. MODEL PREDICTION
# ---------------------------------

y_pred = model.predict(X_test)


# ---------------------------------
# 9. MODEL EVALUATION
# ---------------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R2 Score:", r2)


# Actual vs Predicted graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

low = min(y_test.min(), y_pred.min())
high = max(y_test.max(), y_pred.max())

plt.plot([low, high], [low, high], "--")

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.savefig("visualizations/actual_vs_predicted.png")
plt.show()


# ---------------------------------
# 10. USER BASED PREDICTION
# ---------------------------------

print("\nENTER HOUSE DETAILS")

area = float(input("Enter area in square feet: "))

bedrooms = int(input("Enter number of bedrooms: "))

bathrooms = int(input("Enter number of bathrooms: "))

age = float(input("Enter house age: "))

distance = float(input("Enter distance from city in km: "))

user_data = pd.DataFrame(
    [[area, bedrooms, bathrooms, age, distance]],
    columns=[
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_years",
        "Distance_to_city_km"
    ]
)

predicted_price = model.predict(user_data)

print("\nPREDICTED HOUSE PRICE")

print("Estimated Price:", round(predicted_price[0], 2), "Lakhs")
