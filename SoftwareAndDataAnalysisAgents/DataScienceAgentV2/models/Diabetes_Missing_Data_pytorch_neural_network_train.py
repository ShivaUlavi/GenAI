# --- Auto-injected configuration (DataScienceAgentV2) ---
train_path = '/workspace/data/splits/Diabetes_Missing_Data_train.csv'
test_path = '/workspace/data/splits/Diabetes_Missing_Data_test.csv'
target_column = 'Class'
task_type = 'binary_classification'
imputation_strategy = 'KNN'
encoding_strategy = 'None'
scaling_strategy = 'StandardScaler'
tuning_strategy = 'GridSearchCV'
output_model_path = '/workspace/models/Diabetes_Missing_Data_pytorch_neural_network.pt'
# --- End auto-injected configuration ---
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# 1. Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 2. Drop missing rows if strategy requires it
if imputation_strategy == 'Drop':
    train_df = train_df.dropna().reset_index(drop=True)
    test_df = test_df.dropna().reset_index(drop=True)

# 3. Split features and target
X_train_full = train_df.drop(columns=[target_column])
y_train_full = train_df[target_column]

X_test = test_df.drop(columns=[target_column])
y_test = test_df[target_column]

# 4. Train-validation split (stratified for classification)
stratify_target = y_train_full if task_type in ['binary_classification', 'multiclass_classification'] else None
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.20,
    random_state=42,
    stratify=stratify_target
)

# 5. Build ColumnTransformer
cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

transformers = []

# Numerical transformer pipeline
num_steps = []
if imputation_strategy == 'KNN':
    num_steps.append(('imputer', KNNImputer()))
elif imputation_strategy in ['Mean', 'Median', 'Most_Frequent']:
    strategy_map = {'Mean': 'mean', 'Median': 'median', 'Most_Frequent': 'most_frequent'}
    num_steps.append(('imputer', SimpleImputer(strategy=strategy_map.get(imputation_strategy, 'mean'))))

if scaling_strategy == 'StandardScaler':
    num_steps.append(('scaler', StandardScaler()))
elif scaling_strategy == 'MinMaxScaler':
    num_steps.append(('scaler', MinMaxScaler()))

if num_cols and num_steps:
    transformers.append(('num', Pipeline(num_steps), num_cols))

# Categorical transformer pipeline (only if categorical columns exist)
if cat_cols:
    cat_steps = []
    if imputation_strategy != 'Drop':
        cat_steps.append(('imputer', SimpleImputer(strategy='most_frequent')))
    if encoding_strategy == 'OneHot':
        cat_steps.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))
    elif encoding_strategy == 'Ordinal':
        cat_steps.append(('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)))
    
    if cat_steps:
        transformers.append(('cat', Pipeline(cat_steps), cat_cols))

preprocessor = ColumnTransformer(transformers=transformers, remainder='passthrough')

# 6. Fit ONLY on X_train, transform val and test
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)
X_test_proc = preprocessor.transform(X_test)

# 7. Encode targets if needed
if task_type in ['binary_classification', 'multiclass_classification']:
    if y_train.dtype == 'object' or not np.issubdtype(y_train.dtype, np.number):
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_val = le.transform(y_val)
        y_test = le.transform(y_test)
    else:
        y_train = y_train.to_numpy()
        y_val = y_val.to_numpy()
        y_test = y_test.to_numpy()
else:
    y_train = y_train.to_numpy()
    y_val = y_val.to_numpy()
    y_test = y_test.to_numpy()

# 8. Setup Device and Data Loaders
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_tensor = torch.tensor(X_train_proc, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_val_tensor = torch.tensor(X_val_proc, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

X_test_tensor = torch.tensor(X_test_proc, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=64, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=64, shuffle=False)

input_dim = X_train_proc.shape[1]

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features)
        )
        
    def forward(self, x):
        return self.net(x)

criterion = nn.BCEWithLogitsLoss()

# 9. Hyperparameter tuning using Validation loss
best_lr = 0.001
best_hidden_dim = 64

if tuning_strategy != 'None':
    candidate_lrs = [0.01, 0.001]
    candidate_hidden_dims = [32, 64]
    best_val_loss = float('inf')

    for h_dim in candidate_hidden_dims:
        for lr in candidate_lrs:
            tune_model = MLP(input_dim, h_dim, out_features=1).to(device)
            optimizer = torch.optim.Adam(tune_model.parameters(), lr=lr)

            # Train tuning model for 15 epochs
            for epoch in range(15):
                tune_model.train()
                for batch_x, batch_y in train_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    preds = tune_model(batch_x)
                    loss = criterion(preds, batch_y)
                    loss.backward()
                    optimizer.step()

            # Evaluate on validation set
            tune_model.eval()
            val_loss = 0.0
            val_samples = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    preds = tune_model(batch_x)
                    loss = criterion(preds, batch_y)
                    val_loss += loss.item() * batch_x.size(0)
                    val_samples += batch_x.size(0)
            
            mean_val_loss = val_loss / val_samples
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_lr = lr
                best_hidden_dim = h_dim

    print(f"Best Hyperparameters: learning_rate={best_lr}, hidden_dim={best_hidden_dim}")

# Train final model with best hyperparameters for 40 epochs
model = MLP(input_dim, best_hidden_dim, out_features=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=best_lr)

for epoch in range(40):
    model.train()
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()

# 10. Held-out test evaluation
model.eval()
all_preds = []
all_probs = []
all_targets = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        logits = model(batch_x)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).int()

        all_probs.extend(probs.cpu().numpy().flatten())
        all_preds.extend(preds.cpu().numpy().flatten())
        all_targets.extend(batch_y.numpy().flatten())

all_targets = np.array(all_targets)
all_preds = np.array(all_preds)
all_probs = np.array(all_probs)

test_acc = accuracy_score(all_targets, all_preds)
test_f1 = f1_score(all_targets, all_preds, zero_division=0)
test_roc_auc = roc_auc_score(all_targets, all_probs)

print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test F1: {test_f1:.4f}")
print(f"Test ROC-AUC: {test_roc_auc:.4f}")

# 11. Save PyTorch artifact
output_dir = os.path.dirname(output_model_path)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)

torch.save(
    {
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "task_type": task_type
    },
    output_model_path
)