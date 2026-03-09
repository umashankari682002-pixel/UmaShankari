#loading required packages
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance
import pickle

#Loading required files

#First file of feature to number mapping
feature_df= pd.read_csv("feature_name_to_number_mapping.csv")

#creating a feature mapping number to feature name
feature_map=dict(zip(feature_df['feature_number'], feature_df['feature_name']))
print("Feature mapping loaded. Sample:")
print(feature_df.head())

#Secondfile of app properties which is a zip file
# the zip file needs to be unzipped for further steps
zip_file = "project2_raw_data.zip"
all_data = []

with zipfile.ZipFile(zip_file, 'r') as z:
#View the files in the zip file
    file_list = [f for f in z.namelist() if f.endswith('.txt')]
    print("\nMonthly files found in ZIP file are as follows:")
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



#changing the data to pandas dataframe
df = pd.DataFrame(all_data)

#Number of rows and columns in the dataset
print("\n Number of rows and columns in the data:", df.shape)

#inspecting the first few rows
print(df.head())

print("\nList of propoerties for study(columns):")
print(df.columns.tolist())

print("\nNumber of missing values:")
print(df.isna().sum().sum())
df = pd.DataFrame(all_data)

print("\n____Duplicates____")
print(df.duplicated().sum())
df = df.drop_duplicates()
print("\nDuplicates removed")

print("Number of rows and columns after removing duplicates:", df.shape)

#checking for columns with no values
all_missing_cols = df.columns[df.isna().all()]
print("Columns with all missing values:", list(all_missing_cols))

#Converting risk_score to binary target
# High-risk if risk_score >= 0.3 and risk_score<0.3 labelled as Low-risk
df['target'] = (df['risk_score'] >= 0.3).astype(int)

# Features and target
X = df.drop(columns=['risk_score', 'target'])
y = df['target']

print("\nX shape:", X.shape)
print("y shape:", y.shape)
print("Class distribution:\n", y.value_counts())

#Train-test-validate split
# Spliting the data set in 60\20\20

#Test data 20%
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

#splitting to training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)# 0.25 of rest of data which means 0.25 of 80% which is 20% of whole data

print("\nNumber of rows and columns in Train data :", X_train.shape)
print("Number of rows and columns in Validation shape:", X_val.shape)
print("Number of rows ad columns in Test shape:", X_test.shape)

# Using HistGradientBoostingClassifier with 0.4 thresholfd
gb_model1 = HistGradientBoostingClassifier(max_iter=200, random_state=42, class_weight='balanced')
gb_model1.fit(X_train, y_train)
#with threshold inline (0.4)
y_pred = (gb_model1.predict_proba(X_val)[:, 1] >= 0.4).astype(int)
print("\n Histgradient booster classifier performance with threshold 0.4\n" ,classification_report(y_val, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))



 #Using HistGradientBoostingClassifier with 0.45 threshold
gb_model2 = HistGradientBoostingClassifier(max_iter=200, random_state=42, class_weight='balanced')
gb_model2.fit(X_train, y_train)
#with threshold inline (0.45)
y_pred = (gb_model2.predict_proba(X_val)[:, 1] > 0.45).astype(int)
print("\n Histgradient booster classifier performance with threshold 0.45\n" ,classification_report(y_val, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))


#USING SMOTE

# Droping fully missing columns as it creates warnings
all_missing_cols = X_train.columns[X_train.isna().all()]
X_train = X_train.drop(columns=all_missing_cols)
X_val = X_val.drop(columns=all_missing_cols)
X_test = X_test.drop(columns=all_missing_cols)

# Save the updated column names for later to use in permutation importance
feature_names = X_train.columns

# Fill missing values with median
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)


# Applying SMOTE
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print("count Before SMOTE:", y_train.value_counts())
print("count After SMOTE:", pd.Series(y_train_smote).value_counts())

# USing histgradient booster with smote
gb_model_smote = HistGradientBoostingClassifier(
    max_iter=400,
    learning_rate=0.05,
    max_depth=10,
    min_samples_leaf=20,
    random_state=42
)
gb_model_smote.fit(X_train_smote, y_train_smote)
val_probs = gb_model_smote.predict_proba(X_val)[:,1]

y_pred = (val_probs > 0.4).astype(int)

print("\nHistgradient booster with SMOTE with threshold 0.4")
print(classification_report(y_val, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))


# using light gradient booster with smote
lgb_model = LGBMClassifier(
    n_estimators=800,
    learning_rate=0.03,
    num_leaves=80,
    max_depth=15,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight='balanced',
    random_state=42
)

lgb_model.fit(X_train_smote, y_train_smote)
y_pred = lgb_model.predict(X_val)
print("Light gradient booster")
print(classification_report(y_val, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))



# ---------------- permutation Importance ---------------- #

#to convert numpy arrays back to DataFrame for permutation importance to recover column names
X_val_df = pd.DataFrame(X_val, columns=feature_names)
print("\n converted np to pd\n")
perm_result = permutation_importance(
    gb_model_smote,
    X_val_df,
    y_val,
    n_repeats=3,
    random_state=42,
    scoring='f1',
    n_jobs=-1
)
importances = perm_result.importances_mean
print("\n permutation importance calcuted")
feat_df = pd.DataFrame({
     "feature": X_val_df.columns,
    "importance": importances
}).sort_values(by="importance", ascending=False)
print("\n dataframe created")

# plot top 20 features
plt.figure(figsize=(12,6))
plt.barh(feat_df["feature"].head(20)[::-1], feat_df["importance"].head(20)[::-1])
plt.xlabel("Importance")
plt.title("Top 20 Important Features (Permutation Importance)")
plt.tight_layout()
plt.show()

#CREATING A PICKLE FILE
# storing everything needed into single dictionary
model_package = {
    "model": gb_model_smote,
    "imputer": imputer,
    "feature_names": feature_names
}

with open("histgbm_smote.pkl", "wb") as f:
    pickle.dump( model_package , f)

