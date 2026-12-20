
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
ART_DIR = BASE / "artifacts"
SPLIT_DIR = ART_DIR / "splits"
TARGET = "Product_Store_Sales_Total"
ART_DIR.mkdir(exist_ok=True)

tr_path = SPLIT_DIR / "train.csv"
te_path = SPLIT_DIR / "test.csv"
if not tr_path.exists() or not te_path.exists():
    raise FileNotFoundError(
        "Train/test split files are missing. Run scripts/data_prep.py first."
    )

train_set = pd.read_csv(tr_path)
test_set = pd.read_csv(te_path)
X_tr = train_set.drop(columns=[TARGET])
y_tr = train_set[TARGET]
X_te = test_set.drop(columns=[TARGET])
y_te = test_set[TARGET]

cat_cols = X_tr.select_dtypes(include=["object"]).columns.tolist()
num_cols = X_tr.select_dtypes(exclude=["object"]).columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
])
pipe = Pipeline([
    ("prep", prep),
    ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
])
grid = {
    "model__n_estimators": [100, 160, 220],
    "model__max_depth": [None, 12, 20],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}
tune = RandomizedSearchCV(
    pipe, grid, n_iter=6, cv=3, scoring="neg_mean_absolute_error",
    random_state=42, n_jobs=-1, verbose=0
)
tune.fit(X_tr, y_tr)
best = tune.best_estimator_
pred = best.predict(X_te)
scores = {
    "MAE": float(mean_absolute_error(y_te, pred)),
    "RMSE": float(mean_squared_error(y_te, pred) ** 0.5),
    "R2": float(r2_score(y_te, pred))
}
joblib.dump(best, ART_DIR / "best_model.joblib")
pd.DataFrame(tune.cv_results_).sort_values("rank_test_score").to_csv(
    ART_DIR / "experiment_results.csv", index=False
)
with open(ART_DIR / "metrics.json", "w", encoding="utf-8") as out:
    json.dump({"best_params": tune.best_params_, "test_metrics": scores}, out, indent=2)
print("Loaded train/test workflow artifact:", SPLIT_DIR)
print("Best parameters:", tune.best_params_)
print("Test metrics:", scores)
print("Saved model and experiment results to:", ART_DIR)
