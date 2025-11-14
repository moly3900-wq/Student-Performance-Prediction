# train_save_model.py
import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset (expects student-mat.csv in same folder)
csv_path = "student-mat.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"dataset not found: {csv_path}. Download from UCI and place it here.")

df = pd.read_csv(csv_path, sep=';')

# Prepare X, y
X = df.drop(columns=["G3"])
y = df["G3"]

# Column lists
categorical = X.select_dtypes(include=["object"]).columns.tolist()
numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

# OneHotEncoder compatibility check
from sklearn import __version__ as sklearn_version
from packaging import version
if version.parse(sklearn_version) >= version.parse("1.4"):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
else:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("onehot", ohe)]), categorical),
    ],
    remainder="drop",
)

# Build pipeline with RandomForest
pipe = Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])

# Train on full data (or you can split & validate)
print("Training model...")
pipe.fit(X, y)

# Optional quick eval (train predictions)
preds = pipe.predict(X)
rmse = sqrt(mean_squared_error(y, preds))
print(f"Trained on full data. Train RMSE = {rmse:.3f}")

# Save pipeline with the filename your app expects
save_name = "best_model_pipeline.joblib"
joblib.dump(pipe, save_name)
print(f"Saved pipeline as: {save_name}")

