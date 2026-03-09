import pickle
import pandas as pd
import numpy as np
import os
print("\n packages loaded")

model_path = "histgbm_smote.pkl"
# checking for pickle file if exist or not
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' not found!")

with open(model_path, "rb") as f:
    model_package = pickle.load(f)
model = model_package.get("model")
imputer = model_package.get("imputer", None)
feature_names = model_package.get("feature_names")
if model is None or imputer is None or feature_names is None:
    raise ValueError("Model or feature names or imputer missing in pickle!")

#sample data
sample_input = {
    "NtOpenSection": [4, 0],
    "RegOpenKeyExW": [6, 1],
    "file_opened": [12, 3],
    "file_read": [9, 2],
    "regkey_written": [3, 0]
}

X_sample = pd.DataFrame(sample_input)

#allign the column names
X_sample = X_sample.reindex(columns=feature_names, fill_value=np.nan)

# Fill in missinmg values
if imputer is not None:
    X_sample = imputer.transform(X_sample)


pred_class = model.predict(X_sample)
pred_prob = model.predict_proba(X_sample)[:, 1]

# converting to high and low risk
risk_labels = np.where(pred_class == 1, "High Risk", "Low Risk")

#results
results = pd.DataFrame({
    "Predicted Risk": risk_labels,
    "High Risk Probability": pred_prob
})

print("\nApplication risk predictions")
print(results)