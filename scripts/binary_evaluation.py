"""Shared test-set metrics for notebook 01 (logistic regression) and 02 (CNN)."""

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)


def report_binary_test_results(
    y_test,
    y_pred,
    *,
    y_scores=None,
    best_validation_accuracy=None,
    validation_detail="",
):
    """Print the same summary blocks in both notebooks so results are easy to compare."""
    if best_validation_accuracy is not None:
        suffix = f" ({validation_detail})" if validation_detail else ""
        print(f"Best validation accuracy: {best_validation_accuracy:.3f}{suffix}")
        print()

    print(classification_report(
        y_test,
        y_pred,
        target_names=["no_tumor", "tumor"],
    ))

    # One number for "how often is the model right overall?"
    print(f"Accuracy (overall):         {accuracy_score(y_test, y_pred):.3f}")

    # Treats both classes equally even when one has more images than the other.
    print(f"Balanced accuracy:          {balanced_accuracy_score(y_test, y_pred):.3f}")

    if y_scores is not None:
        try:
            auc = roc_auc_score(y_test, y_scores)
            print(f"ROC-AUC:                    {auc:.3f}")
            print("  (1.0 is perfect, 0.5 is no better than guessing)")
        except ValueError:
            print("ROC-AUC:                    not available for this test set")

    print()
    print("Confusion matrix (rows = true label, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["no_tumor", "tumor"]
    )
    plt.show()