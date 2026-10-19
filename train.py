import argparse
import os

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris_classification_experiment")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=5)
    args = parser.parse_args()

    n_estimators = args.n_estimators
    max_depth = args.max_depth
    random_state = 42
    dataset_version = "v2.0"

    data = pd.read_csv("data/dataset.csv")
    x = data.drop(columns=["target"])
    y = data["target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    with mlflow.start_run(run_name=f"RandomForest_{n_estimators}_{max_depth}"):
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("dataset_version", dataset_version)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        model.fit(x_train, y_train)

        predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="macro")

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        for step in range(1, 6):
            fake_loss = 0.5 / step
            mlflow.log_metric("train_loss", fake_loss, step=step)

        os.makedirs("plots", exist_ok=True)
        plt.figure(figsize=(6, 4))
        plt.title("Feature Importances")
        plt.bar(x.columns, model.feature_importances_)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig("plots/feature_importance.png")
        plt.close()

        mlflow.log_artifact("plots/feature_importance.png", artifact_path="plots")

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="random_forest_model",
            input_example=x_test.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"Experiment finished. Accuracy: {accuracy:.4f}, F1: {f1:.4f}")


if __name__ == "__main__":
    main()
