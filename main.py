"""Point d'entrée : exécute les étapes du pipeline via la ligne de commande."""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument(
        "--step",
        choices=["prepare", "train", "evaluate", "all"],
        default="all",
        help="Étape à exécuter",
    )
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)

    if args.step == "prepare":
        print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")

    elif args.step == "train":
        model = train_model(x_train, y_train)
        save_model(model, MODEL_PATH)

    elif args.step == "evaluate":
        model = load_model(MODEL_PATH)
        evaluate_model(model, x_test, y_test)

    elif args.step == "all":
        model = train_model(x_train, y_train)
        save_model(model, MODEL_PATH)
        model = load_model(MODEL_PATH)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
