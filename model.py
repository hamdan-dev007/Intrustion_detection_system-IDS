import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# =========================
# 🔥 STEP 1: LOAD DATA
# =========================
print("Loading datasets...")

df1 = pd.read_csv('CIC Dataset/Wednesday-workingHours.pcap_ISCX.csv')
df2 = pd.read_csv('CIC Dataset/Thursday-WorkingHours.pcap_ISCX.csv')
df3 = pd.read_csv('CIC Dataset/Friday-WorkingHours.pcap_ISCX.csv')

# Clean column names
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()
df3.columns = df3.columns.str.strip()

# =========================
# 🔥 STEP 2: ALIGN COLUMNS (IMPORTANT)
# =========================
common_cols = sorted(list(set(df1.columns) & set(df2.columns) & set(df3.columns)))

df1 = df1[common_cols]
df2 = df2[common_cols]
df3 = df3[common_cols]

# Combine datasets
df = pd.concat([df1, df2, df3], ignore_index=True)

print("\n✅ Combined Dataset Shape:", df.shape)
print("\nOriginal Label Distribution:")
print(df['Label'].value_counts())

# =========================
# 🔥 STEP 3: SMART SAMPLING (BETTER THAN RANDOM)
# =========================
df = df.groupby('Label', group_keys=False).apply(
    lambda x: x.sample(min(len(x), 5000), random_state=42)
)

print("\nAfter Balanced Sampling:")
print(df['Label'].value_counts())

# =========================
# 🔥 STEP 4: CLEAN DATA
# =========================
df = df.drop(['Flow ID', 'Timestamp'], axis=1, errors='ignore')

labels = df['Label']
df = df.drop('Label', axis=1)

# Keep only numeric
df = df.select_dtypes(include=[np.number])

# Handle bad values
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

# Restore labels
df['Label'] = labels.values

# =========================
# 🔥 STEP 5: REMOVE RARE CLASSES
# =========================
counts = df['Label'].value_counts()
valid_labels = counts[counts >= 50].index   # stricter threshold

df = df[df['Label'].isin(valid_labels)]

print("\nAfter removing rare classes:")
print(df['Label'].value_counts())

# =========================
# 🔥 STEP 6: ENCODE LABELS
# =========================
label_encoder = LabelEncoder()
df['Label'] = label_encoder.fit_transform(df['Label'])

joblib.dump(label_encoder, "label_encoder.pkl")

print("\nEncoded Labels:")
print(dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

# =========================
# 🔥 STEP 7: FEATURES & TARGET
# =========================
X = df.drop('Label', axis=1)
y = df['Label']

# Save feature names (VERY IMPORTANT)
joblib.dump(X.columns.tolist(), "features.pkl")

# =========================
# 🔥 STEP 8: SCALE DATA
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "scaler.pkl")

# =========================
# 🔥 STEP 9: TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 🔥 STEP 10: MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=25,
    min_samples_split=5,
    class_weight='balanced_subsample',
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")
model.fit(X_train, y_train)

# =========================
# 🔥 STEP 11: EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# 🔥 STEP 12: SAVE MODEL
# =========================
joblib.dump(model, "model.pkl")

print("\n✅ Model, scaler, features, and label encoder saved!")

# =========================
# 🔥 FINAL CHECK
# =========================
print("\nFinal Label Distribution:")
print(pd.Series(y).value_counts())