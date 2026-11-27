import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.pipeline import Pipeline

# 1. Load dataset
df = pd.read_csv("data/telco_churn.csv")

print("Original dataset shape:", df.shape)


# 2. Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)


# 3. Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])


# 4. Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

print("\nDataset shape after cleaning:", df.shape)


# 5. Check data types
print("\nColumn data types:")
print(df.dtypes)


# 6. Understand numerical columns
print("\nNumerical data summary:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())


# 7. Check customer churn distribution
print("\nChurn distribution:")
print(df["Churn"].value_counts())


# 8. Visualize churn distribution
df["Churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()


# 9. Understand churn based on contract type
churn_by_contract = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn percentage by contract:")
print(churn_by_contract["Yes"])


# 10. Visualize churn by contract
churn_by_contract["Yes"].plot(kind="bar")

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Customers Who Churned (%)")
plt.tight_layout()
plt.show()


# STEP 4: FEATURE ENGINEERING AND PREPROCESSING

# Remove customer ID
df = df.drop(columns=["customerID"])

# Separate input features and target
X = df.drop(columns=["Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})

# Identify numerical columns
numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# Identify categorical columns
categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# Split data into training and testing sets
# Split 20% for final testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Split remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Create preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit preprocessing on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply same preprocessing to validation data
X_val_processed = preprocessor.transform(X_val)

print("\nDATA SPLIT:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nPREPROCESSING COMPLETED!")

# Display results
# Display preprocessing results
print("\nPREPROCESSING COMPLETED!")

print("Training data:", X_train_processed.shape)
print("Validation data:", X_val_processed.shape)
print("Testing data:", X_test.shape)


# STEP 5: MODEL TRAINING

# Create two machine learning models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# Store model results
results = {}

# Train and compare models using validation data
for name, model in models.items():

    # Train the model
    model.fit(X_train_processed, y_train)

    # Predict validation data
    y_val_pred = model.predict(X_val_processed)

    # Calculate metrics
    accuracy = accuracy_score(y_val, y_val_pred)
    precision = precision_score(y_val, y_val_pred, zero_division=0)
    recall = recall_score(y_val, y_val_pred, zero_division=0)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)

    # Store results
    results[name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    print("\nMODEL:", name)
    print("Validation Accuracy:", round(accuracy, 3))
    print("Validation Precision:", round(precision, 3))
    print("Validation Recall:", round(recall, 3))
    print("Validation F1:", round(f1, 3))

# STEP 6: SELECT THE BEST MODEL

best_model_name = None
best_f1 = -1

for name, result in results.items():

    if result["f1"] > best_f1:
        best_f1 = result["f1"]
        best_model_name = name

print("\nSELECTED MODEL:", best_model_name)
print("Validation F1:", round(best_f1, 3))


# STEP 7: TRAIN FINAL MODEL ON TRAINING + VALIDATION DATA

# Combine training and validation data
X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

# Create complete ML pipeline
final_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", models[best_model_name])
])

# Train final model on combined data
final_model.fit(X_train_full, y_train_full)


# STEP 8: FINAL EVALUATION ON TEST DATA

y_test_pred = final_model.predict(X_test)

print("\nFINAL TEST RESULTS")

print("Accuracy:", round(
    accuracy_score(y_test, y_test_pred), 3
))

print("Precision:", round(
    precision_score(y_test, y_test_pred, zero_division=0), 3
))

print("Recall:", round(
    recall_score(y_test, y_test_pred, zero_division=0), 3
))

print("F1 Score:", round(
    f1_score(y_test, y_test_pred, zero_division=0), 3
))

# Compare training and testing F1 scores
train_pred = final_model.predict(X_train_full)

print("\nOVERFITTING CHECK")
print("Training F1:", round(
    f1_score(y_train_full, train_pred), 3
))
print("Testing F1:", round(
    f1_score(y_test, y_test_pred), 3
))


# Detailed classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_test_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
))


# Display confusion matrix
print("CONFUSION MATRIX")
print(confusion_matrix(y_test, y_test_pred))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_test_pred,
    display_labels=["No Churn", "Churn"]
)

plt.title("Customer Churn Confusion Matrix")
plt.tight_layout()
plt.show()


# STEP 9: SAVE FINAL MODEL

joblib.dump(final_model, "models/churn_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")


# STEP 10: TEST THE SAVED MODEL

loaded_model = joblib.load("models/churn_model.pkl")

# Select one customer from test data
sample_customer = X_test.iloc[[0]]

# Make prediction
prediction = loaded_model.predict(sample_customer)[0]

# Calculate churn probability
probability = loaded_model.predict_proba(sample_customer)[0][1]

print("\nSAVED MODEL TEST")

print("Prediction:",
      "Churn" if prediction == 1 else "No Churn")

print("Churn Probability:", round(probability * 100, 2), "%")

print("\nPROJECT TRAINING COMPLETED!")
