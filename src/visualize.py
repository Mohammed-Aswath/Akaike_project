import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "outputs"


def plot_confusion_matrix(cm, model_name):

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{model_name}.png")
    plt.close()


def plot_feature_importance(model, feature_names, model_name):

    importance = model.feature_importances_

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importance, y=feature_names)

    plt.title(f"{model_name} Feature Importance")

    plt.savefig(f"{OUTPUT_DIR}/feature_importance_{model_name}.png")
    plt.close()
