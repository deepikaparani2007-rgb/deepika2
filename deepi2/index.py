# 1. Import Required Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score


# 2. Load California Housing Dataset

dataset = pd.read_csv("data.csv")
df = dataset.copy()

# Normalize the CSV column names to the names used throughout this script.
df = df.rename(columns={
    "housing_median_age": "HouseAge",
    "median_house_value": "MedHouseVal"
})

print("Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Create Categorical Attribute

df["HouseAgeGroup"] = pd.cut(
    df["HouseAge"],
    bins=[0, 20, 40, 60, 100],
    labels=["New", "Middle", "Old", "Very Old"]
)

print("\nDataset with Categorical Feature:")
print(df.head())


# 4. Compute Correlation Heatmap

plt.figure(figsize=(12, 8))

correlation = df.select_dtypes(include=np.number).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("California Housing Correlation Heatmap")
plt.tight_layout()
plt.show()


# 5. Separate Features and Target

X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]


# Identify Numerical and Categorical Columns

numerical_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()


# 6. Split Dataset into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 7. Impute Missing Values, Scale and Encode Features

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# 8. Define Alpha Hyperparameters

alpha_values = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}


# 9. Ridge Regression with GridSearchCV

ridge_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    alpha_values,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

ridge_predictions = ridge_grid.predict(X_test)

print("\nRidge Regression Best Alpha:",
      ridge_grid.best_params_)

print("Ridge Regression Best CV Score:",
      ridge_grid.best_score_)


# 10. Lasso Regression with GridSearchCV

lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    alpha_values,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

lasso_predictions = lasso_grid.predict(X_test)

print("\nLasso Regression Best Alpha:",
      lasso_grid.best_params_)

print("Lasso Regression Best CV Score:",
      lasso_grid.best_score_)


# 11. Evaluate Both Models

print("\nRidge Regression Results")

print("R2 Score:",
      r2_score(y_test, ridge_predictions))

print("RMSE:",
      np.sqrt(mean_squared_error(y_test, ridge_predictions)))


print("\nLasso Regression Results")

print("R2 Score:",
      r2_score(y_test, lasso_predictions))

print("RMSE:",
      np.sqrt(mean_squared_error(y_test, lasso_predictions)))


# 12. Plot Predicted vs Actual Values

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, predictions, title in [
    (axes[0], ridge_predictions, "Ridge Regression"),
    (axes[1], lasso_predictions, "Lasso Regression")
]:

    ax.scatter(
        y_test,
        predictions,
        alpha=0.4
    )

    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        "r--"
    )

    ax.set_title(title)
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")

plt.tight_layout()
plt.show()


# 13. Plot Residual Distribution Curves

ridge_residuals = y_test - ridge_predictions

lasso_residuals = y_test - lasso_predictions

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.histplot(
    ridge_residuals,
    kde=True,
    ax=axes[0]
)

axes[0].set_title("Ridge Residual Distribution")
axes[0].set_xlabel("Residuals")

sns.histplot(
    lasso_residuals,
    kde=True,
    ax=axes[1]
)

axes[1].set_title("Lasso Residual Distribution")
axes[1].set_xlabel("Residuals")

plt.tight_layout()
plt.show()


# 14. Compare Model Performance

results = pd.DataFrame({
    "Model": ["Ridge Regression", "Lasso Regression"],
    "Best Alpha": [
        ridge_grid.best_params_["model__alpha"],
        lasso_grid.best_params_["model__alpha"]
    ],
    "R2 Score": [
        r2_score(y_test, ridge_predictions),
        r2_score(y_test, lasso_predictions)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, ridge_predictions)),
        np.sqrt(mean_squared_error(y_test, lasso_predictions))
    ]
})

print("\nModel Comparison:")
print(results)
