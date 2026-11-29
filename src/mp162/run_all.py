"""End-to-end runner: audit -> train v1 -> monitor & retrain v2 -> holdout predictions -> findings.yaml."""

import os
import yaml

from src.mp162.cleaning import load_params
from src.mp162.data_audit import audit_data
from src.mp162.monitor_and_retrain import monitor_and_retrain
from src.mp162.predict_holdout import predict_holdout
from src.mp162.train import train_v1


def main():
    params = load_params("params.yaml")

    # Remove old mlflow.db if re-running from scratch so versions stay cleanly 1 and 2
    if os.path.exists("mlflow.db"):
        os.remove("mlflow.db")

    print("=== STEP 1: Auditing train.csv for all 7 data issues ===")
    data_issues = audit_data("params.yaml")

    print("\n=== STEP 2: Training v1 models & registering Version 1 ===")
    tracking_info = train_v1("params.yaml")

    print("\n=== STEP 3: Monitoring drift (PSI & wing MAE) & retraining v2 ===")
    mon_out = monitor_and_retrain(
        best_model_name=tracking_info["best_model_name"],
        params_path="params.yaml",
    )

    print("\n=== STEP 4: Predicting holdout_features.csv with @champion ===")
    predict_holdout("params.yaml")

    findings = {
        "group_id": "G061",
        "problem_id": "MP162",
        "data_issues": data_issues,
        "tracking": {
            "experiment_name": tracking_info["experiment_name"],
            "best_run_id": tracking_info["best_run_id"],
            "registered_model_name": tracking_info["registered_model_name"],
            "champion_version": mon_out["champion_version"],
        },
        "monitoring": mon_out["monitoring"],
    }

    findings_path = params["data"]["findings_out"]
    os.makedirs(os.path.dirname(findings_path), exist_ok=True)
    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print(f"\n=== ALL DONE! Updated {findings_path} successfully. ===")


if __name__ == "__main__":
    main()
