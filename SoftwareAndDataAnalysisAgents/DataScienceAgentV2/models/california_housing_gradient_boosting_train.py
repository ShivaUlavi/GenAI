# --- Auto-injected configuration (DataScienceAgentV2) ---
train_path = '/workspace/data/splits/california_housing_train.csv'
test_path = '/workspace/data/splits/california_housing_test.csv'
target_column = 'MedHouseVal'
task_type = 'regression'
imputation_strategy = 'None'
encoding_strategy = 'None'
scaling_strategy = 'StandardScaler'
tuning_strategy = 'RandomizedSearchCV'
output_model_path = '/workspace/models/california_housing_gradient_boosting.pkl'
# --- End auto-injected configuration ---
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load data and split features and target
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=[target_column])
y_train = train_df[target_column]
X_test = test_df.drop(columns=[target_column])
y_test = test_df[target_column]

# 2. Preprocessing pipeline
num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()

num_transformer = Pipeline(steps=[("scaler", StandardScaler())])

preprocessor = ColumnTransformer(transformers=[("num", num_transformer, num_cols)])

# 3. Model and composite pipeline
model = GradientBoostingRegressor(random_state=42)

pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# 4. Hyperparameter search on training data
param_distributions = {
    "model__n_estimators": [50, 100, 150],
    "model__learning_rate": [0.05, 0.1, 0.2],
    "model__max_depth": [3, 4, 5],
}

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_distributions,
    n_iter=6,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)

search.fit(X_train, y_train)
print(f"Best Parameters: {search.best_params_}")
best_model = search.best_estimator_

# 5. Evaluate on held-out test data
y_pred = best_model.predict(X_test)

rmse = root_mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test RMSE: {rmse:.4f}")
print(f"Test MAE: {mae:.4f}")
print(f"Test R2: {r2:.4f}")

# 6. Save model artifact
os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
joblib.dump(best_model, output_model_path)
print(f"Model saved to {output_model_path}")