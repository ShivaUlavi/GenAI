# --- Auto-injected configuration (DataScienceAgentV2) ---
train_path = '/workspace/data/splits/openml_ilpd_train.csv'
test_path = '/workspace/data/splits/openml_ilpd_test.csv'
target_column = 'target'
task_type = 'binary_classification'
imputation_strategy = 'None'
encoding_strategy = 'OneHotEncoding'
scaling_strategy = 'StandardScaler'
tuning_strategy = 'RandomizedSearchCV'
output_model_path = '/workspace/models/openml_ilpd_gradient_boosting.pkl'
# --- End auto-injected configuration ---
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# 1. Load data and split features/target
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=[target_column])
y_train = train_df[target_column]
X_test = test_df.drop(columns=[target_column])
y_test = test_df[target_column]

# 2. Encode target if non-numeric
if not pd.api.types.is_numeric_dtype(y_train):
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test = le.transform(y_test)

# 3. Preprocessing pipelines
num_cols = X_train.select_dtypes(include=['number']).columns.tolist()
num_transformer = Pipeline(steps=[('scaler', StandardScaler())])

cat_cols = X_train.select_dtypes(exclude=['number']).columns.tolist()
cat_transformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols),
    ]
)

# 4. Model and Pipeline assembly
model = GradientBoostingClassifier(random_state=42)
pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

# 5. Hyperparameter search and training
param_distributions = {
    'model__n_estimators': [50, 100, 150],
    'model__learning_rate': [0.05, 0.1, 0.2],
    'model__max_depth': [3, 4, 5],
}

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_distributions,
    n_iter=6,
    cv=5,
    scoring='f1_weighted',
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)

print(f"Best Parameters: {search.best_params_}")
best_model = search.best_estimator_

# 6. Evaluation on test set
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
auc = roc_auc_score(y_test, y_prob)

print(f"Test Accuracy: {acc:.4f}")
print(f"Test F1: {f1:.4f}")
print(f"Test ROC-AUC: {auc:.4f}")

# 7. Save model artifact
os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
joblib.dump(best_model, output_model_path)
print(f"Model saved successfully to {output_model_path}")