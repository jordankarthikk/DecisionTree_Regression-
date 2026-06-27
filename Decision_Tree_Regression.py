# ==============================================================
# DECISION TREE REGRESSION
# ==============================================================

# -------------------------
# 1. Import Libraries
# -------------------------
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# -------------------------
# 2. Create Manual Dataset
# -------------------------
data = {
    "Experience": [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        11, 12, 13, 14, 15,
        16, 17, 18, 19, 20
    ],

    "Salary": [
        25000, 30000, 35000, 42000, 48000,
        55000, 62000, 70000, 78000, 85000,
        92000, 100000, 108000, 116000, 125000,
        135000, 145000, 156000, 168000, 180000
    ]
}

df = pd.DataFrame(data)

# -------------------------
# 3. Features & Target
# -------------------------
X = df.drop("Salary", axis=1)
y = df["Salary"]

# -------------------------
# 4. Train Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------
# 5. Create Base Model
# -------------------------
model = DecisionTreeRegressor(random_state=42)

# -------------------------
# 6. Hyperparameter Grid
# -------------------------
param_grid = {

    "criterion": [
        "squared_error",
        "friedman_mse"
    ],

    "max_depth": [
        3, 5, 7, 10, None
    ],

    "min_samples_split": [
        2, 5, 10, 20
    ],

    "min_samples_leaf": [
        1, 2, 4, 8
    ],

    "max_features": [
        None,
        "sqrt",
        "log2"
    ]
}

# -------------------------
# 7. Grid Search CV
# -------------------------
grid_search = GridSearchCV(

    estimator=model,

    param_grid=param_grid,

    scoring="r2",

    cv=5,

    n_jobs=-1,

    verbose=1

)

# -------------------------
# 8. Train
# -------------------------
grid_search.fit(X_train, y_train)

# -------------------------
# 9. Best Hyperparameters
# -------------------------
print("Best Parameters")
print(grid_search.best_params_)

print()

print("Best CV R2 Score")
print(grid_search.best_score_)

# -------------------------
# 10. Best Model
# -------------------------
best_model = grid_search.best_estimator_

# -------------------------
# 11. Prediction
# -------------------------
y_pred = best_model.predict(X_test)

# -------------------------
# 12. Evaluation
# -------------------------
print("R2 Score")
print(r2_score(y_test, y_pred))

print()

print("Mean Absolute Error")
print(mean_absolute_error(y_test, y_pred))

print()

print("Mean Squared Error")
print(mean_squared_error(y_test, y_pred))

# -------------------------
# 13. All Grid Search Results
# -------------------------
results = pd.DataFrame(grid_search.cv_results_)

print(
    results[
        [
            "params",
            "mean_test_score",
            "rank_test_score"
        ]
    ].sort_values(
        by="rank_test_score"
    ).head()
)