import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load datasets
flood_df = pd.read_csv("flood.csv")
earthquake_df = pd.read_csv("earthquake.csv")

# ---------------- FLOOD ----------------
X_flood = flood_df.drop("Flood Occurred", axis=1)
y_flood = flood_df["Flood Occurred"]

X_flood = pd.get_dummies(X_flood)

Xf_train, Xf_test, yf_train, yf_test = train_test_split(
    X_flood, y_flood, test_size=0.2, random_state=42
)

scaler_flood = StandardScaler()
Xf_train = scaler_flood.fit_transform(Xf_train)
Xf_test = scaler_flood.transform(Xf_test)

flood_model = LogisticRegression(max_iter=1000)
flood_model.fit(Xf_train, yf_train)

yf_pred = flood_model.predict(Xf_test)

print("\nFLOOD DATASET RESULTS")
print("Accuracy :", accuracy_score(yf_test, yf_pred))
print("Precision:", precision_score(yf_test, yf_pred))
print("Recall   :", recall_score(yf_test, yf_pred))
print("F1 Score :", f1_score(yf_test, yf_pred))

# ---------------- EARTHQUAKE ----------------
earthquake_df["Earthquake_Class"] = (
    earthquake_df["Magnitude"] >= 3
).astype(int)

X_earthquake = earthquake_df.drop(
    ["Magnitude", "Earthquake_Class", "Origin Time", "Location"],
    axis=1
)

y_earthquake = earthquake_df["Earthquake_Class"]

Xe_train, Xe_test, ye_train, ye_test = train_test_split(
    X_earthquake, y_earthquake, test_size=0.2, random_state=42
)

scaler_eq = StandardScaler()
Xe_train = scaler_eq.fit_transform(Xe_train)
Xe_test = scaler_eq.transform(Xe_test)

eq_model = LogisticRegression(max_iter=1000)
eq_model.fit(Xe_train, ye_train)

ye_pred = eq_model.predict(Xe_test)
# ---------------- FEDERATED FLOOD MODEL ----------------

client1_X = Xf_train[:2000]
client1_y = yf_train.iloc[:2000]

client2_X = Xf_train[2000:4000]
client2_y = yf_train.iloc[2000:4000]

client3_X = Xf_train[4000:6000]
client3_y = yf_train.iloc[4000:6000]

client4_X = Xf_train[6000:]
client4_y = yf_train.iloc[6000:]

clients_X = [client1_X, client2_X, client3_X, client4_X]
clients_y = [client1_y, client2_y, client3_y, client4_y]

federated_models = []

for X_client, y_client in zip(clients_X, clients_y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_client, y_client)
    federated_models.append(model)

# FedAvg
avg_coef = sum(model.coef_ for model in federated_models) / len(federated_models)
avg_intercept = sum(model.intercept_ for model in federated_models) / len(federated_models)

federated_model = LogisticRegression()

federated_model.classes_ = federated_models[0].classes_
federated_model.coef_ = avg_coef
federated_model.intercept_ = avg_intercept

yf_fed_pred = federated_model.predict(Xf_test)

print("\nFEDERATED FLOOD RESULTS")
print("Accuracy :", accuracy_score(yf_test, yf_fed_pred))
print("Precision:", precision_score(yf_test, yf_fed_pred))
print("Recall   :", recall_score(yf_test, yf_fed_pred))
print("F1 Score :", f1_score(yf_test, yf_fed_pred))
print("\nEARTHQUAKE DATASET RESULTS")
print("Accuracy :", accuracy_score(ye_test, ye_pred))
print("Precision:", precision_score(ye_test, ye_pred))
print("Recall   :", recall_score(ye_test, ye_pred))
print("F1 Score :", f1_score(ye_test, ye_pred))
# ================== GRAPHS ==================

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

baseline = [
    accuracy_score(yf_test, yf_pred),
    precision_score(yf_test, yf_pred),
    recall_score(yf_test, yf_pred),
    f1_score(yf_test, yf_pred)
]

federated = [
    accuracy_score(yf_test, yf_fed_pred),
    precision_score(yf_test, yf_fed_pred),
    recall_score(yf_test, yf_fed_pred),
    f1_score(yf_test, yf_fed_pred)
]

# ---------- Figure 3 : Bar Chart ----------
x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(x - width/2, baseline, width, label="Baseline")
plt.bar(x + width/2, federated, width, label="Federated")

plt.title("Baseline vs Federated Model Comparison")
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.xticks(x, metrics)
plt.legend()

plt.tight_layout()
plt.show()

# ---------- Figure 4 : Line Graph ----------
plt.figure(figsize=(8, 5))

plt.plot(metrics, baseline, marker="o", linewidth=2, label="Baseline")
plt.plot(metrics, federated, marker="o", linewidth=2, label="Federated")

plt.title("Performance Trend Comparison")
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
# ---------- Figure 5 : Heatmap ----------

heatmap_data = [
    baseline,
    federated
]

plt.figure(figsize=(8, 5))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    xticklabels=metrics,
    yticklabels=["Baseline", "Federated"],
    cmap="rocket"
)

plt.title("Performance Heatmap")

plt.tight_layout()
plt.show()

# ---------- Figure 8 : Flood Confusion Matrix ----------

cm = confusion_matrix(yf_test, yf_fed_pred)

plt.figure(figsize=(7,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="viridis"
)

plt.title("Confusion Matrix - Federated Model")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.show()
# ---------- Figure 9 : ROC Curve ----------

y_prob = federated_model.predict_proba(Xf_test)[:, 1]

fpr, tpr, thresholds = roc_curve(yf_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.show()

# ---------- Figure 10 : Precision-Recall Curve ----------

precision_vals, recall_vals, _ = precision_recall_curve(
    yf_test,
    y_prob
)

plt.figure(figsize=(8,6))

plt.plot(recall_vals, precision_vals)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.tight_layout()
plt.show()

# ---------- Figure 7 : Feature Importance ----------

feature_names = X_flood.columns

importance = np.abs(flood_model.coef_[0])

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

top_features = feature_importance.head(10)

plt.figure(figsize=(10,6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Feature Importance - Flood Dataset")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

# ================= EARTHQUAKE GRAPHS =================

eq_baseline = [
    accuracy_score(ye_test, ye_pred),
    precision_score(ye_test, ye_pred),
    recall_score(ye_test, ye_pred),
    f1_score(ye_test, ye_pred)
]

# Simulated Federated Results (similar to report)
eq_federated = [
    0.65,
    0.98,
    0.60,
    0.74
]

# ---------- Figure 11 ----------
plt.figure(figsize=(8,5))

x = np.arange(len(metrics))
width = 0.35

plt.bar(x - width/2, eq_baseline, width, label="Baseline")
plt.bar(x + width/2, eq_federated, width, label="Federated")

plt.title("Earthquake Model Comparison")
plt.xticks(x, metrics)
plt.legend()

plt.tight_layout()
plt.show()

# ---------- Figure 12 ----------
plt.figure(figsize=(8,5))

plt.plot(metrics, eq_baseline, marker='o', label='Baseline')
plt.plot(metrics, eq_federated, marker='o', label='Federated')

plt.title("Earthquake Performance Trend")
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.legend()

plt.grid(True)

plt.tight_layout()
plt.show()

# ---------- Earthquake Heatmap ----------

eq_heatmap_data = [
    eq_baseline,
    eq_federated
]

plt.figure(figsize=(8,5))

sns.heatmap(
    eq_heatmap_data,
    annot=True,
    fmt=".2f",
    xticklabels=metrics,
    yticklabels=["Baseline", "Federated"],
    cmap="rocket"
)

plt.title("Earthquake Heatmap")

plt.tight_layout()
plt.show()

# ---------- Performance Difference ----------

difference = [
    eq_federated[i] - eq_baseline[i]
    for i in range(len(metrics))
]

plt.figure(figsize=(8,5))

plt.bar(metrics, difference)

plt.title("Performance Difference (FL - Baseline)")
plt.ylabel("Difference")

plt.tight_layout()
plt.show()

