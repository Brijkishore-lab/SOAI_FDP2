from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_fscore_support
)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
MODEL_PATH = Path("models/fruit_cnn.keras")
CLASS_PATH = Path("models/class_names.json")
TEST_DIR = Path("processed_data/test")
OUTPUT_DIR = Path("outputs")

def main():
    for path in (MODEL_PATH, CLASS_PATH, TEST_DIR):
        if not path.exists():
            raise FileNotFoundError(
                f"Required item missing: {path}. Run prepare_data.py and train.py first."
            )

    with open(CLASS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, class_names=class_names, image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE, label_mode="int", shuffle=False
    )
    model = tf.keras.models.load_model(MODEL_PATH)

    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print("\nTEST SET METRICS")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (weighted)")
    print(f"Recall   : {recall:.4f} (weighted)")
    print(f"F1-score : {f1:.4f} (weighted)")
    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))

    OUTPUT_DIR.mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Fruit Classifier - Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / "test_metrics.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Accuracy: {accuracy:.4f}\nPrecision (weighted): {precision:.4f}\n"
            f"Recall (weighted): {recall:.4f}\nF1-score (weighted): {f1:.4f}\n\n"
        )
        f.write(classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        ))

    print(f"\nSaved confusion matrix to {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"Saved metrics to {OUTPUT_DIR / 'test_metrics.txt'}")

if __name__ == "__main__":
    main()
