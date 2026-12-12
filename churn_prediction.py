"""
Customer Churn Prediction (IBM Telco dataset, Excel version)
Install : pip install pandas numpy matplotlib seaborn scikit-learn openpyxl joblib
Run     : python churn_prediction_improved.py
Keep Telco_customer_churn.xlsx in the same folder as this file.
"""

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

DATA_PATH = "Telco_customer_churn.xlsx"
SHOW_PLOTS = True   # False kar do agar sirf images save karni hain
if not SHOW_PLOTS:
    matplotlib.use("Agg")


def finish_plot(filename):
    """Har graph ko image ki tarah save karo (GitHub README ke liye) aur dikhao."""
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ---------------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------------
df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()          # column names ke extra spaces hatao
print("Dataset Shape:", df.shape)
print(df.head())

# ---------------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------------
df = df.drop_duplicates()

# Total Charges kuch rows mein blank text hota hai -> number banao
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

# Ye wo naye customers hain jinhone abhi tak kuch pay nahi kiya, isliye 0 bharo
# (pehle NaN rehne se Logistic Regression error deta tha)
df["Total Charges"] = df["Total Charges"].fillna(0)

df = df.dropna(subset=["Churn Label"])
print("\nBache hue missing values:", int(df.isnull().sum().sum()))

# ---------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------
print("\nChurn Distribution:\n", df["Churn Label"].value_counts())
print("\nChurn %:\n", (df["Churn Label"].value_counts(normalize=True) * 100).round(1))

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn Label")
plt.title("Customer Churn Distribution")
finish_plot("eda_churn_distribution.png")

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn Label")
plt.title("Churn by Contract")
finish_plot("eda_churn_by_contract.png")

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender", hue="Churn Label")
plt.title("Churn by Gender")
finish_plot("eda_churn_by_gender.png")

# ---------------------------------------------------------------
# 4. DATA PREPROCESSING
# ---------------------------------------------------------------
# Column names kabhi "Customer ID" hote hain, kabhi "CustomerID", isliye
# spaces hata kar, lowercase karke match karte hain.
drop_keys = {
    # ID aur location columns (model ko inki zarurat nahi)
    "customerid", "count", "country", "state", "city",
    "zipcode", "latlong", "latitude", "longitude",
    # LEAKAGE columns: ye churn ka answer pehle se bata dete hain
    "churnvalue",    # Churn Label ka 0/1 version (sabse bada leakage)
    "churnscore", "cltv", "churnreason",
}
cols_to_drop = [c for c in df.columns
                if c.replace(" ", "").lower() in drop_keys]
print("\nDrop kiye gaye columns:", cols_to_drop)
df = df.drop(columns=cols_to_drop)

# Target: Yes -> 1, No -> 0
y = df["Churn Label"].map({"Yes": 1, "No": 0})
X = pd.get_dummies(df.drop(columns=["Churn Label"]), drop_first=True)

print("Input Shape:", X.shape)
print("Output Shape:", y.shape)

# ---------------------------------------------------------------
# 5. TRAIN TEST SPLIT
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------------------------------------------
# 6 & 7. MODELS
# ---------------------------------------------------------------
# Pipeline = scaling + model ek saath (scaling sirf train data se seekhi jaati hai)
# class_weight="balanced" dono models mein, taaki comparison fair rahe
lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))

# Random Forest ko scaling ki zarurat nahi hoti
rf_model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42)

models = {"Logistic Regression": lr_model, "Random Forest": rf_model}
predictions, rows = {}, []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions[name] = pred
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
    })
    print(f"\n{name.upper()} RESULTS")
    print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))

# ---------------------------------------------------------------
# 8. CONFUSION MATRICES
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, pred) in zip(axes, predictions.items()):
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d",
                cmap="Blues", ax=ax,
                xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
finish_plot("confusion_matrices.png")

# ---------------------------------------------------------------
# 9. MODEL COMPARISON
# ---------------------------------------------------------------
results = pd.DataFrame(rows).round(3)
print("\nMODEL COMPARISON")
print(results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

# ---------------------------------------------------------------
# 10. FEATURE IMPORTANCE (churn ke sabse bade reasons)
# ---------------------------------------------------------------
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
print("\nTop 5 features:\n", importances.sort_values(ascending=False).head(5).round(3))

plt.figure(figsize=(8, 5))
importances.sort_values().tail(10).plot(kind="barh", color="teal")
plt.title("Top 10 Features (Random Forest)")
finish_plot("feature_importance.png")

# ---------------------------------------------------------------
# 11. BEST MODEL (F1 score ke hisaab se) save karo
# ---------------------------------------------------------------
best_name = results.sort_values("F1 Score", ascending=False).iloc[0]["Model"]
joblib.dump(models[best_name], "best_churn_model.joblib")
print(f"\nBest Model: {best_name} (saved as best_churn_model.joblib)")
print("PROJECT COMPLETED SUCCESSFULLY!")
