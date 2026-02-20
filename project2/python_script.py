#libraries needed
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import zipfile
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

#loading required files

feature_df= pd.read_csv("feature_name_to_number_mapping.csv")

#create a feature mapping number-> feature name
feature_map=dict(zip(feature_df['feature_number'], feature_df['feature_name']))
print("Feature mapping loaded. Sample:")
print(feature_df.head())

# 2️⃣ Open the ZIP file
zip_file = "project2_raw_data.zip"
all_data = []

with zipfile.ZipFile(zip_file, 'r') as z:
    # list all monthly files
    file_list = [f for f in z.namelist() if f.endswith('.txt')]
    print("\nMonthly files found in ZIP:")
    print(file_list)

    # read each file
    for file_name in file_list:
        with z.open(file_name) as f:
            for line in f:
                # decode line
                line = line.decode('utf-8').strip()
                if not line:
                    continue

                parts = line.split()
                risk_score = float(parts[0])
                features = {}

                # parse feature_number:feature_value
                for item in parts[1:]:
                    num, val = item.split(":")
                    num = int(num)
                    val = float(val)
                    # map number to name
                    feature_name = feature_map.get(num, f"feature_{num}")
                    features[feature_name] = val

                # add risk score
                features['risk_score'] = risk_score
                all_data.append(features)



#Convert to pandas DataFrame
df = pd.DataFrame(all_data)

#inspect rows
print("\nData loaded! Shape:", df.shape)
print(df.head())

print("\n____Data shape_____")
print(df.shape)

print("\n____Column Names____")
print(df.columns.tolist())

print("\n____First five rows____")
print(df.head())

print("\n____Missing values____")
print(df.isna().sum().sum())

print("\n____Duplicates____")
print(df.duplicated().sum())

print("\nRemoving duplicates...")
df = df.drop_duplicates()
print("New shape after removing duplicates:", df.shape)


#Convert risk_score to binary target

# High-risk if risk_score >= 0.3, else Low-risk
df['target'] = (df['risk_score'] >= 0.3).astype(int)

# Features and target
X = df.drop(columns=['risk_score', 'target'])
y = df['target']

print("\nX shape:", X.shape)
print("y shape:", y.shape)
print("Class distribution:\n", y.value_counts())

#Train-test-validate split

# Split into train+val (60%), validation (20%), test (20%)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)  # 0.25 * 0.8 = 0.2

print("\nTrain shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

#Train Gradient Boosted Classifier

from sklearn.ensemble import HistGradientBoostingClassifier

# Using HistGradientBoostingClassifier which supports missing values (NaN)
gb_model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
gb_model.fit(X_train, y_train)

# Predict on validation set

# Get predicted probabilities for class 1
val_probs = gb_model.predict_proba(X_val)[:, 1]

# Loop through thresholds from 0.3 to 0.7 to balance class 0 recall vs class 1 precision
best_threshold = 0.5
best_score = 0

for t in np.arange(0.3, 0.71, 0.01):
    preds = (val_probs > t).astype(int)
    cm = confusion_matrix(y_val, preds)
    # Recall for class 0
    recall_0 = cm[0, 0] / cm[0].sum()
    # Precision for class 1
    precision_1 = cm[1, 1] / cm[:, 1].sum()

    # Score: give weight to improving minority recall without hurting majority too much
    score = 0.7 * recall_0 + 0.3 * precision_1

    if score > best_score:
        best_score = score
        best_threshold = t

# Apply the best threshold
y_val_pred = (val_probs > best_threshold).astype(int)

print("\n===== GRADIENT BOOSTED CLASSIFIER PERFORMANCE (Validation) =====")
print(classification_report(y_val, y_val_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_val_pred))

#Feature importance
try:
    importances = gb_model.feature_importances_
except AttributeError:
    from sklearn.inspection import permutation_importance
    sample_idx = X_val.sample(5000, random_state=42).index
    perm_result = permutation_importance(
        gb_model, X_val.loc[sample_idx], y_val.loc[sample_idx],
        n_repeats=5, random_state=42, scoring='f1', n_jobs=-1
    )
    importances = perm_result.importances_mean

feat_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': importances
}).sort_values(by='importance', ascending=False)

plt.figure(figsize=(12,6))
plt.barh(feat_df['feature'][:20][::-1], feat_df['importance'][:20][::-1], color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Top 20 Features - Gradient Boosted Classifier")
plt.tight_layout()
plt.show()

#save to pickle

with open("application_risk_model_xgb.pkl", "wb") as f:
    pickle.dump(gb_model, f)