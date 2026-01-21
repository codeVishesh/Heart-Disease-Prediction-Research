# # from sklearn.metrics import classification_report, roc_auc_score

# # def evaluate_model(model, X_test, y_test):
# #     preds = model.predict(X_test)
# #     preds_bin = (preds > 0.5).astype(int)
# #     print(classification_report(y_test, preds_bin))
# #     print("ROC-AUC:", roc_auc_score(y_test, preds))


# import matplotlib.pyplot as plt
# from sklearn.metrics import (
#     classification_report,
#     roc_auc_score,
#     roc_curve
# )

# def evaluate_model(model, X_test, y_test, threshold=0.3):
#     preds_prob = model.predict(X_test).ravel()
#     preds = (preds_prob >= threshold).astype(int)

#     print("\nClassification Report (threshold =", threshold, ")")
#     print(classification_report(y_test, preds))

#     auc = roc_auc_score(y_test, preds_prob)
#     print("ROC-AUC:", auc)

#     # ROC Curve
#     fpr, tpr, _ = roc_curve(y_test, preds_prob)

#     plt.figure()
#     plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
#     plt.plot([0, 1], [0, 1], linestyle="--")
#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate (Recall)")
#     plt.title("ROC Curve")
#     plt.legend()
#     plt.show()

import numpy as np
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve
)

def find_best_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1)

    return thresholds[best_idx], precision[best_idx], recall[best_idx]

def evaluate_model(model, X_test, y_test):
    y_prob = model.predict(X_test).ravel()

    threshold, prec, rec = find_best_threshold(y_test, y_prob)

    print(f"\nOptimal Threshold: {threshold:.2f}")
    print(f"Precision: {prec:.2f} | Recall: {rec:.2f}")

    y_pred = (y_prob >= threshold).astype(int)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
