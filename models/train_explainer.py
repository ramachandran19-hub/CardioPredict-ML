import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =========================================
# LOAD DATASET
# =========================================

dataset = pd.read_csv("data/heart.csv")

# =========================================
# FEATURES & TARGET
# =========================================

X = dataset.drop("target", axis=1)
y = dataset["target"]

# =========================================
# SCALE
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# XGBOOST EXPLAINER MODEL
# =========================================

xgb_explainer = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    random_state=42
)

xgb_explainer.fit(X_train, y_train)

# =========================================
# SAVE MODEL
# =========================================

joblib.dump(
    xgb_explainer,
    "models/xgb_explainer.pkl"
)

print("✅ XGBoost explainer model saved.")