import pandas as pd
import numpy as np
import joblib

from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    xgb_available = True
except:
    xgb_available = False


# =====================
# LOAD DATA
# =====================

df = pd.read_csv("data/quikr_car.csv")

print("Dataset Loaded")
print(df.head())


# =====================
# DATA CLEANING
# =====================

df = df.dropna()

df['year'] = df['year'].astype(int)

df['Price'] = df['Price'].astype(int)

df['kms_driven'] = (
    df['kms_driven']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['kms_driven'] = pd.to_numeric(
    df['kms_driven'],
    errors='coerce'
)

df = df.dropna()

df['kms_driven'] = df['kms_driven'].astype(int)

df['fuel_type'] = df['fuel_type'].fillna("Petrol")

print("Rows after cleaning:", len(df))
print(df.head())

# =====================
# FEATURE ENGINEERING
# =====================

current_year = datetime.now().year

df['car_age'] = current_year - df['year']


# =====================
# FEATURES / TARGET
# =====================

X = df[
    [
        'name',
        'company',
        'year',
        'kms_driven',
        'fuel_type',
        'car_age'
    ]
]

y = df['Price']


# =====================
# TRAIN TEST SPLIT
# =====================
print("Dataset Shape:", df.shape)
print(df.head())
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =====================
# PREPROCESSOR
# =====================

column_trans = ColumnTransformer(
    [
        (
            'onehot',
            OneHotEncoder(handle_unknown='ignore'),
            ['name', 'company', 'fuel_type']
        )
    ],
    remainder='passthrough'
)


# =====================
# MODELS
# =====================

models = {
    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    random_state=42)
}


if xgb_available:
    models["XGBoost"] = XGBRegressor()


# =====================
# MODEL COMPARISON
# =====================

results = {}

best_score = -999
best_pipeline = None
best_model_name = ""


for model_name, model in models.items():

    pipe = Pipeline(
        [
            ('preprocessor', column_trans),
            ('regressor', model)
        ]
    )

    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_test)

    score = r2_score(y_test, predictions)

    results[model_name] = score

    print(f"{model_name} R2 Score = {score:.4f}")

    if score > best_score:
        best_score = score
        best_pipeline = pipe
        best_model_name = model_name


print("\n======================")
print("BEST MODEL")
print("======================")
print(best_model_name)
print("R2 Score =", best_score)
print(f"Best Model: {best_model_name}")

# CROSS VALIDATION HERE

from sklearn.model_selection import cross_val_score
df = df[df['Price'] < df['Price'].quantile(0.99)]

from sklearn.model_selection import KFold

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    best_pipeline,
    X,
    y,
    cv=kf,
    scoring='r2'

)

print("\nCross Validation Scores:")
print(scores)

print("Average R2:")
print(scores.mean())

# SAVE MODEL

joblib.dump(
    best_pipeline,
    "models/best_model.pkl"
)


# =====================
# SAVE MODEL
# =====================

joblib.dump(
    best_pipeline,
    "models/best_model.pkl"
)

print("\nModel Saved Successfully")
print("models/best_model.pkl")