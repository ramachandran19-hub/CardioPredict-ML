import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier

from xgboost import XGBClassifier

# =========================================
# LOAD DATASET
# =========================================

dataset = pd.read_csv(
    "data/heart.csv"
)

# =========================================
# FINAL USER-FRIENDLY FEATURES
# =========================================

features = [

    "age",
    "sex",
    "cp",
    "chol",
    "fbs",
    "thalach"
]

X = dataset[features]

y = dataset["target"]

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)

# =========================================
# SCALER
# =========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

# =========================================
# MODELS
# =========================================

lr = LogisticRegression()

rf = RandomForestClassifier(

    n_estimators=200,

    random_state=42
)

xgb = XGBClassifier(

    n_estimators=200,

    max_depth=4,

    learning_rate=0.05,

    random_state=42
)

# =========================================
# ENSEMBLE MODEL
# =========================================

ensemble_model = VotingClassifier(

    estimators=[

        ('lr', lr),
        ('rf', rf),
        ('xgb', xgb)

    ],

    voting='hard'
)

# =========================================
# TRAIN
# =========================================

ensemble_model.fit(

    X_train_scaled,
    y_train
)

xgb.fit(

    X_train_scaled,
    y_train
)

# =========================================
# SAVE MODELS
# =========================================

joblib.dump(

    ensemble_model,

    "models/ensemble_model.pkl"
)

joblib.dump(

    scaler,

    "models/scaler.pkl"
)

joblib.dump(

    xgb,

    "models/xgb_explainer.pkl"
)

print("✅ FINAL CLEAN MODELS TRAINED")