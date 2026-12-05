
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 2. Load dataset
df = pd.read_csv(
    "dataset/set5_crop_recommendation.csv"
)

df.columns = df.columns.str.strip().str.lower()

print("\n========== DATASET INFORMATION ==========")
print("Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nStatistics:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())

# 3. Actual dataset columns
features = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "temperature_c",
    "rainfall_mm",
    "soil_ph",
    "humidity_pct"
]

target = "crop"

# Validate columns
required = features + [target]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("\nAll required columns found!")

# 4. Data cleaning
df = df.drop_duplicates()
df = df.dropna(subset=[target])

# 5. EDA - Crop distribution
plt.figure(figsize=(9, 5))

sns.countplot(data=df, x="crop")

plt.title("Crop Distribution")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/crop_distribution.png")
plt.close()

# 6. EDA - Rainfall vs Crop
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="crop",
    y="rainfall_mm"
)

plt.title("Rainfall vs Crop")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/rainfall_crop.png")
plt.close()

# 7. Features and target
X = df[features]
y = df[target]

print("\nCrop Categories:", y.unique())
print("Total Categories:", y.nunique())

# 8. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 9. Define models
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "DecisionTree": DecisionTreeClassifier(
        random_state=42
    )
}

# 10. MLflow experiment
mlflow.set_experiment("Crop_Recommendation")

best_model = None
best_score = -1
best_name = ""

results = []

# 11. Train and evaluate
for name, classifier in models.items():

    print("\n==========", name, "==========")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation metrics
        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        # 12. Log parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        mlflow.log_params(
            classifier.get_params()
        )

        # 13. Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # 14. FIX: Log model using pickle format
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="pickle"
        )

        # 15. Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=model.classes_,
            yticklabels=model.classes_
        )

        plt.title(name + " Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plot_path = f"plots/{name}_confusion.png"

        plt.savefig(plot_path)
        plt.close()

        # Log confusion matrix artifact
        mlflow.log_artifact(plot_path)

        # Store results
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        # Select best model
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

# 16. Model comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "plots/model_comparison.csv",
    index=False
)

# 17. Save best model
joblib.dump(
    best_model,
    "models/best_crop_model.pkl"
)

# 18. Final result
print("\n========== FINAL RESULT ==========")
print("Best Model:", best_name)
print("Best Macro F1 Score:", best_score)
print("Model saved successfully!")

print("\nAll tasks completed successfully!")
