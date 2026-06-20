# ═══════════════════════════════════════════════════════════════
#  Predictive Modeling Using Machine Learning
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)

# ── 1. LOAD DATA ──────────────────────────────────────────────
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
print("Dataset shape:", df.shape)
print(df['target'].value_counts())

# ── 2. FEATURES & TARGET ──────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. SCALING ────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 4. TRAIN MODELS ───────────────────────────────────────────
lr = LogisticRegression(max_iter=1000, random_state=42)
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)
print("\n✅ All 3 models trained!")

# ── 5. EVALUATE ───────────────────────────────────────────────
models = {
    "Logistic Regression": (lr, lr.predict(X_test), lr.predict_proba(X_test)[:,1]),
    "Decision Tree":       (dt, dt.predict(X_test), dt.predict_proba(X_test)[:,1]),
    "Random Forest":       (rf, rf.predict(X_test), rf.predict_proba(X_test)[:,1]),
}

for name, (model, y_pred, y_prob) in models.items():
    print(f"\n{'='*45}\n  {name}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred,
          target_names=['Malignant','Benign']))

# ── 6. CONFUSION MATRIX ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, (_, y_pred, _)) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Mal','Ben']).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name)
plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150)
plt.show()
print("✅ Saved: confusion_matrices.png")

# ── 7. ROC CURVES ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
colors = ['steelblue', 'seagreen', 'darkorange']
for (name, (_, _, y_prob)), color in zip(models.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{name} (AUC={roc_auc:.2f})")
ax.plot([0,1],[0,1],'k--',lw=1,label='Random (0.50)')
ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
       title='ROC Curves — Model Comparison')
ax.legend()
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150)
plt.show()
print("✅ Saved: roc_curves.png")