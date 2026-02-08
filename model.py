import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier


# ===============================
# 1. LOAD DATASET
# ===============================
df = pd.read_csv("diabetes/diabetes.csv")

# ===============================
# 2. DATA CLEANING
# ===============================
# Replace impossible zero values with NaN
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

# Fill missing values using median
df.fillna(df.median(), inplace=True)

# ===============================
# 3. SPLIT FEATURES & TARGET
# ===============================
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ===============================
# 4. TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 5. FEATURE SCALING
# ===============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 6. MACHINE LEARNING MODEL
# ===============================
ml_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
ml_model.fit(X_train, y_train)

# ===============================
# 7. DEEP LEARNING MODEL
# ===============================
dl_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=800,
    random_state=42
)
dl_model.fit(X_train, y_train)

# ===============================
# 8. ENSEMBLE PREDICTION
# ===============================
ml_pred = ml_model.predict(X_test)
dl_pred = dl_model.predict(X_test)

final_pred = (ml_pred + dl_pred) >= 1

accuracy = accuracy_score(y_test, final_pred)

print("Final Ensemble Accuracy:", round(accuracy * 100, 2), "%")

# ===============================
# 9. SAVE MODELS
# ===============================
pickle.dump(ml_model, open("ml_model.pkl", "wb"))
pickle.dump(dl_model, open("dl_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Models saved successfully!")
