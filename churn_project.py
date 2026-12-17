"""Customer Segmentation and Churn Analytics.
Dataset: Telco Customer Churn (Kaggle). Keep the CSV in the same folder as this file.
Run: python churn_project.py
"""
import sqlite3
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load and clean
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["Churned"] = (df["Churn"] == "Yes").astype(int)
print("Customers:", len(df))

# 2. SQL analysis
db = sqlite3.connect(":memory:")
df.to_sql("customers", db, index=False)
for col in ["Contract", "InternetService"]:
    q = f"""SELECT {col}, COUNT(*) AS customers,
            ROUND(100.0 * AVG(Churned), 1) AS churn_pct
            FROM customers GROUP BY {col} ORDER BY churn_pct DESC"""
    print(pd.read_sql(q, db), "\n")

# 3. Customer segments (K-Means)
X_seg = StandardScaler().fit_transform(df[["tenure", "MonthlyCharges", "TotalCharges"]])
df["Segment"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X_seg)
print(df.groupby("Segment")[["tenure", "MonthlyCharges", "Churned"]].mean().round(2), "\n")

# 4. Churn models
X = pd.get_dummies(df.drop(columns=["customerID", "Churn", "Churned", "Segment"]), drop_first=True)
y = df["Churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)

models = {
    "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=1000),
                            scaler.transform(X_train), scaler.transform(X_test)),
    "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                      class_weight="balanced", random_state=42), X_train, X_test),
}
for name, (model, train, test) in models.items():
    model.fit(train, y_train)
    pred = model.predict(test)
    auc = roc_auc_score(y_test, model.predict_proba(test)[:, 1])
    print(f"{name}: ROC-AUC {auc:.2f}, recall {recall_score(y_test, pred):.2f}, "
          f"precision {precision_score(y_test, pred):.2f}")

# 5. Charts
(df.groupby("Contract")["Churned"].mean() * 100).plot(kind="bar", title="Churn % by contract")
plt.tight_layout()
plt.savefig("churn_by_contract.png")
plt.close()

importance = pd.Series(models["Random Forest"][0].feature_importances_, index=X.columns)
importance.nlargest(10).sort_values().plot(kind="barh", title="Top churn drivers")
plt.tight_layout()
plt.savefig("churn_drivers.png")
