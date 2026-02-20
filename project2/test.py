import pickle
import pandas as pd
import numpy as np

# Load trained model
with open("application_risk_model_xgb.pkl", "rb") as f:
    model = pickle.load(f)

# ✅ Get EXACT feature list used during training
feature_names = model.feature_names_in_

# Create a small sample input (partial features only)
sample_input = {
    "NtOpenSection": [4, 0],
    "RegOpenKeyExW": [6, 1],
    "file_opened": [12, 3],
    "file_read": [9, 2],
    "regkey_written": [3, 0]
}

X_sample = pd.DataFrame(sample_input)

# ✅ Align input with training feature space
X_sample = X_sample.reindex(columns=feature_names, fill_value=np.nan)

# Predict
predicted_class = model.predict(X_sample)
predicted_prob = model.predict_proba(X_sample)[:, 1]

# Output
results = pd.DataFrame({
    "predicted_risk": predicted_class,
    "high_risk_probability": predicted_prob
})

print("\n=== Application Risk Predictions ===")
print(results)