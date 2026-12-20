"""Download California Housing, compare regression models, evaluate and save the best pipeline."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

print("Downloading/loading the California Housing dataset...")
housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target  # target is in units of $100,000
print("Dataset shape:", X.shape)
print("Missing values:", int(X.isna().sum().sum()))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
}
results = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    results[name] = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "R2": float(r2_score(y_test, predictions)),
    }
    print(name, results[name])

best_name = max(results, key=lambda name: results[name]["R2"])
best_model = models[best_name]
joblib.dump(best_model, MODEL_DIR / "house_price_model.joblib")
metadata = {
    "best_model": best_name,
    "target_unit": "USD",
    "target_multiplier": 100000,
    "features": list(X.columns),
    "results": results,
    "test_size": 0.2,
    "random_state": 42,
}
(MODEL_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))

# Save actual-vs-predicted plot for the notebook/report.
pred = best_model.predict(X_test)
plt.figure(figsize=(7, 5))
plt.scatter(y_test * 100000, pred * 100000, alpha=0.35)
lims = [0, max(float((y_test * 100000).max()), float((pred * 100000).max()))]
plt.plot(lims, lims, linestyle="--")
plt.xlabel("Actual price (USD)")
plt.ylabel("Predicted price (USD)")
plt.title(f"Actual vs Predicted — {best_name}")
plt.tight_layout()
plt.savefig(ROOT / "actual_vs_predicted.png", dpi=150)
print(f"Saved model: {MODEL_DIR / 'house_price_model.joblib'}")
print("Training complete. Commit the models/ folder before deploying.")
