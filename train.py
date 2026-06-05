import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =====================================
# Load Dataset
# =====================================

data = pd.read_csv(
    "data/placement.csv"
)

# =====================================
# Features and Target
# =====================================

X = data.drop(
    "Placed",
    axis=1
)

y = data["Placed"]

# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# Random Forest Model
# =====================================

model = RandomForestClassifier(

    n_estimators=200,

    max_depth=10,

    random_state=42

)

# =====================================
# Train Model
# =====================================

model.fit(
    X_train,
    y_train
)

# =====================================
# Predictions
# =====================================

predictions = model.predict(
    X_test
)

# =====================================
# Accuracy
# =====================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    "\nModel Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

# =====================================
# Feature Importance
# =====================================

feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=True
)

print(
    "\nFeature Importance:\n"
)

print(
    feature_importance
)

# =====================================
# Save Feature Importance
# =====================================

feature_importance.to_csv(
    "data/feature_importance.csv",
    index=False
)

# =====================================
# Save Model
# =====================================

pickle.dump(
    model,
    open(
        "model.pkl",
        "wb"
    )
)

print(
    "\nModel saved successfully"
)