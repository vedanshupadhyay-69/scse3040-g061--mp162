"""Stage 4: PSI drift monitoring, wing-level MAE, 70/30 v2 retraining, and 12% promotion gate."""

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.mp162.cleaning import clean_dataframe, load_params
from src.mp162.train import build_pipeline, compute_sha256, get_candidate_models


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (10 quantile bins) between train and later."""
    exp = pd.Series(expected).dropna().values
    act = pd.Series(actual).dropna().values
    quantiles = np.linspace(0, 100, bins + 1)
    breaks = np.unique(np.percentile(exp, quantiles))
    breaks[0] = -np.inf
    breaks[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=breaks)
    act_counts, _ = np.histogram(act, bins=breaks)
    exp_pct = np.where(exp_counts == 0, 1e-6, exp_counts / len(exp))
    act_pct = np.where(act_counts == 0, 1e-6, act_counts / len(act))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def monitor_and_retrain(
    best_model_name: str = "gradient_boosting",
    params_path: str = "params.yaml",
) -> dict:
    params = load_params(params_path)
    raw_train_path = params["data"]["raw_train"]
    raw_later_path = params["data"]["raw_later"]
    data_sha256 = compute_sha256(raw_train_path)

    train_clean = clean_dataframe(pd.read_csv(raw_train_path), is_train=True)
    later_df = pd.read_csv(raw_later_path)

    num_cols = params["features"]["numeric"]
    cat_cols = params["features"]["categorical"]
    feature_cols = num_cols + cat_cols
    target_col = params["features"]["target"]
    psi_bins = params["model"]["psi_bins"]

    # 1. PSI for every numeric column (cleaned train.csv vs later.csv)
    psi_scores = {
        col: round(compute_psi(train_clean[col], later_df[col], bins=psi_bins), 4)
        for col in num_cols
    }
    most_drifted = max(psi_scores, key=psi_scores.get)

    # 2. Load v1 model and compute MAE per wing on later.csv
    v1_model = joblib.load("models/model_v1.joblib")
    later_preds_v1 = v1_model.predict(later_df[feature_cols])
    later_eval = later_df.copy()
    later_eval["pred_v1"] = later_preds_v1

    mae_by_group = {}
    for wing_name in ["Old Wing", "New Wing", "Annexe"]:
        sub = later_eval[later_eval["wing"] == wing_name]
        mae_by_group[wing_name] = round(
            float(mean_absolute_error(sub[target_col], sub["pred_v1"])), 4
        )
    worst_served = max(mae_by_group, key=mae_by_group.get)

    # 3. Sort later.csv by date, split 70% train / 30% check
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * params["model"]["later_train_fraction"])
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    combined_train = pd.concat([train_clean, later_train], ignore_index=True)

    rs = params["model"]["random_state"]
    candidates = get_candidate_models(rs)
    estimator = candidates.get(best_model_name, candidates["gradient_boosting"])
    v2_model = build_pipeline(estimator, num_cols, cat_cols)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    reg_model_name = params["mlflow"]["registered_model_name"]

    with mlflow.start_run(run_name=f"v2_{best_model_name}_retrained") as run:
        v2_model.fit(combined_train[feature_cols], combined_train[target_col])
        v1_check_preds = v1_model.predict(later_check[feature_cols])
        v2_check_preds = v2_model.predict(later_check[feature_cols])

        mae_v1_check = round(
            float(mean_absolute_error(later_check[target_col], v1_check_preds)), 4
        )
        mae_v2_check = round(
            float(mean_absolute_error(later_check[target_col], v2_check_preds)), 4
        )

        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", best_model_name)
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_metric("mae_v1_on_check", mae_v1_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_check)
        mlflow.log_metric("mae_later", mae_v2_check)
        mlflow.sklearn.log_model(
            v2_model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    # Register v2 as Version 2
    client = MlflowClient(tracking_uri=params["mlflow"]["tracking_uri"])
    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=reg_model_name)

    # 4. Promotion rule: promote v2 only if MAE is >= 12% lower than v1
    min_imp = params["model"]["promotion_min_improvement"]
    improvement = (mae_v1_check - mae_v2_check) / max(mae_v1_check, 1e-9)
    if improvement >= min_imp:
        decision = "promote"
        champion_version = int(mv2.version)
        client.set_registered_model_alias(reg_model_name, "champion", mv2.version)
        joblib.dump(v2_model, params["model"]["output_path"])
    else:
        decision = "keep"
        champion_version = 1

    print(f"PSI scores: {psi_scores} | Most drifted: {most_drifted}")
    print(f"MAE by wing: {mae_by_group} | Worst served: {worst_served}")
    print(
        f"Check MAE -> v1: {mae_v1_check:.4f}, v2: {mae_v2_check:.4f} "
        f"(improvement: {improvement * 100:.2f}%) -> decision: {decision} (champion v{champion_version})"
    )

    return {
        "monitoring": {
            "psi": psi_scores,
            "most_drifted_feature": most_drifted,
            "mae_by_group": mae_by_group,
            "worst_served_group": worst_served,
            "mae_v1_on_check": mae_v1_check,
            "mae_v2_on_check": mae_v2_check,
            "decision": decision,
        },
        "champion_version": champion_version,
    }


if __name__ == "__main__":
    monitor_and_retrain()
