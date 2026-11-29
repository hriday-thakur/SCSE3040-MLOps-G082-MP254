"""Stage 4 drift monitoring, retraining, evaluation, and holdout predictions."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import joblib, mlflow, mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from mp254.data_cleaning import clean_training_data, normalize_seed_variety
from mp254.preprocessing import create_preprocessor

FEATURES = ["rainfall_mm", "fertilizer_kg", "sowing_delay_days", "irrigation_count", "soil_ph", "farm_acres", "seed_variety", "tehsil"]
NUMERIC = FEATURES[:6]
TARGET = "yield_qtl_per_acre"
MODEL_NAME, EXPERIMENT, THRESHOLD = "mp254-wheat-yield", "MP254-Wheat-Yield", 0.08

def prepare(df, training=False):
    data = clean_training_data(df) if training else normalize_seed_variety(df)
    return data[FEATURES].copy(), data[TARGET].astype(float).copy()

def _psi_bin_edges(reference, bins=10):
    values = pd.to_numeric(reference, errors="coerce").dropna().astype(float)
    if values.empty:
        raise ValueError("PSI reference data must contain numeric values")
    low, high = float(values.min()), float(values.max())
    if low == high:
        return np.linspace(low - 0.5, high + 0.5, bins + 1)
    edges = np.linspace(low, high, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges

def psi(reference, current, bins=10):
    """Return PSI using exactly `bins` fixed-width bins from train data."""
    reference = pd.to_numeric(reference, errors="coerce").dropna().astype(float)
    current = pd.to_numeric(current, errors="coerce").dropna().astype(float)
    edges = _psi_bin_edges(reference, bins)
    ref_counts = pd.cut(reference, bins=edges, include_lowest=True).value_counts(sort=False).to_numpy(float)
    cur_counts = pd.cut(current, bins=edges, include_lowest=True).value_counts(sort=False).to_numpy(float)
    epsilon = 1e-6
    ref_share = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * bins)
    cur_share = (cur_counts + epsilon) / (cur_counts.sum() + epsilon * bins)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
def should_promote_v2(v1_mae, v2_mae, threshold=THRESHOLD):
    """Require a positive baseline and at least the threshold improvement."""
    if v1_mae <= 0 or v2_mae < 0 or not all(math.isfinite(x) for x in (v1_mae, v2_mae, threshold)):
        return False
    limit = v1_mae * (1 - threshold)
    return v2_mae <= limit or math.isclose(v2_mae, limit, rel_tol=1e-12, abs_tol=0.0)

def load_registered_model(client, version, root=Path(".")):
    """Load an existing registry version from its checkout-relative artifact."""
    record = client.get_model_version(MODEL_NAME, str(version))
    model_id = record.source.removeprefix("models:/")
    if not model_id.startswith("m-") or "/" in model_id or "\\" in model_id:
        raise ValueError(f"Unsupported registered model source: {record.source}")
    candidates = [root / "mlruns" / "1" / "models" / model_id / "artifacts",
                  root / "mlruns" / "stage4" / "models" / model_id / "artifacts"]
    matches = [path for path in candidates if (path / "MLmodel").is_file() and (path / "model.pkl").is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one complete local artifact for {record.source}; found {len(matches)}")
    return mlflow.sklearn.load_model(str(matches[0].resolve()))

def make_model(params):
    return Pipeline([("preprocessor", create_preprocessor()), ("model", RandomForestRegressor(**params, random_state=42, n_jobs=-1))])

def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    previous = client.get_experiment_by_name(EXPERIMENT + "-Stage4")
    if previous and client.search_runs([previous.experiment_id], "attributes.status = 'FINISHED'", max_results=1):
        raise RuntimeError("A completed Stage 4 run already exists; refusing to overwrite champion, findings or predictions.")
    with open("params.yaml", encoding="utf-8") as f: cfg = yaml.safe_load(f)
    raw_train = pd.read_csv(cfg["data"]["train_path"])
    raw_later = pd.read_csv(cfg["data"]["later_path"])
    holdout = pd.read_csv(cfg["data"]["holdout_path"])
    tx, ty = prepare(raw_train, training=True)
    lx, ly = prepare(raw_later)
    drift = {c: psi(tx[c], lx[c]) for c in NUMERIC}
    most_drifted = max(drift, key=drift.get)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    # Registry version 1 remains the baseline after the service model is promoted.
    v1 = load_registered_model(client, 1)
    v1_later = v1.predict(lx)
    groups = {}
    for group in sorted(raw_later.tehsil.dropna().unique()):
        mask = raw_later.tehsil.eq(group).to_numpy()
        groups[str(group)] = float(mean_absolute_error(ly.to_numpy()[mask], v1_later[mask]))
    worst_group = max(groups, key=groups.get)

    ordered = raw_later.assign(_date=pd.to_datetime(raw_later.date)).sort_values(["_date", "record_id"], kind="stable").reset_index(drop=True)
    split = int(len(ordered) * 0.70)
    adapt, check = ordered.iloc[:split], ordered.iloc[split:]
    ax, ay = prepare(adapt)
    cx, cy = prepare(check)
    v1_mae = float(mean_absolute_error(cy, v1.predict(cx)))
    v2x, v2y = pd.concat([tx, ax], ignore_index=True), pd.concat([ty, ay], ignore_index=True)
    # Match the best v1 configuration recorded in MLflow.
    params = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1}
    v2 = make_model(params).fit(v2x, v2y)
    v2_mae = float(mean_absolute_error(cy, v2.predict(cx)))
    decision = "promote" if should_promote_v2(v1_mae, v2_mae) else "keep"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    stage4_experiment = EXPERIMENT + "-Stage4"
    exp = client.get_experiment_by_name(stage4_experiment)
    if exp is None:
        artifact_uri = (Path("mlruns") / "stage4").resolve().as_uri()
        exp_id = client.create_experiment(stage4_experiment, artifact_location=artifact_uri)
        exp = client.get_experiment(exp_id)
    mlflow.set_experiment(stage4_experiment)
    v1_exp = client.get_experiment_by_name(EXPERIMENT)
    v1_runs = client.search_runs([v1_exp.experiment_id], "tags.mlflow.runName = 'v1-best-registered'", order_by=["attributes.start_time DESC"], max_results=1)
    if not v1_runs: raise RuntimeError("Could not find existing v1-best-registered MLflow run")
    v1_run = v1_runs[0]
    with mlflow.start_run(run_name="stage4-v2-retraining") as run:
        mlflow.log_params(params)
        mlflow.log_param("training_rows", len(v2x))
        mlflow.log_param("later_training_rows", len(ax))
        mlflow.log_param("check_rows", len(cx))
        mlflow.log_param("data_sha256", hashlib.sha256(Path(cfg["data"]["train_path"]).read_bytes()).hexdigest())
        mlflow.log_param("data_sha256_train", hashlib.sha256(Path(cfg["data"]["train_path"]).read_bytes()).hexdigest())
        mlflow.log_param("data_sha256_later", hashlib.sha256(Path(cfg["data"]["later_path"]).read_bytes()).hexdigest())
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_param("decision", decision)
        mlflow.log_metric("mae_v1_on_check", v1_mae)
        mlflow.log_metric("mae_v2_on_check", v2_mae)
        mlflow.log_metric("promotion_threshold", THRESHOLD)
        mlflow.sklearn.log_model(sk_model=v2, name="model", serialization_format="cloudpickle", registered_model_name=MODEL_NAME if decision == "promote" else None)
        v2_run_id = run.info.run_id

    if decision == "promote":
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda item: int(item.version)).version
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        joblib.dump(v2, "models/model.joblib")
        champion = v2
    else:
        version = str(client.get_model_version_by_alias(MODEL_NAME, "champion").version)
        champion = load_registered_model(client, version)
    holdout_x = normalize_seed_variety(holdout)[FEATURES]
    predictions = champion.predict(holdout_x)
    Path("predictions").mkdir(exist_ok=True)
    pd.DataFrame({"record_id": holdout.record_id, "prediction": predictions}).to_csv("predictions/holdout_predictions.csv", index=False, float_format="%.10g")

    findings_path = Path("reports/findings.yaml")
    findings = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    findings["tracking"].update({"experiment_name": EXPERIMENT, "best_run_id": v1_run.info.run_id, "registered_model_name": MODEL_NAME, "champion_version": str(version)})
    findings["monitoring"].update({"psi": {k: round(v, 6) for k, v in drift.items()}, "most_drifted_feature": most_drifted, "mae_by_group": {k: round(v, 6) for k, v in groups.items()}, "worst_served_group": worst_group, "mae_v1_on_check": round(v1_mae, 6), "mae_v2_on_check": round(v2_mae, 6), "decision": decision})
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    print(json.dumps({"psi": drift, "most_drifted_feature": most_drifted, "mae_by_group": groups, "worst_served_group": worst_group, "mae_v1_on_check": v1_mae, "mae_v2_on_check": v2_mae, "decision": decision, "v1_run_id": v1_run.info.run_id, "v2_run_id": v2_run_id, "champion_version": str(version), "holdout_rows": len(holdout)}, indent=2))

if __name__ == "__main__": main()





