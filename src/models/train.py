"""
train.py
--------
Trains a Random Forest churn classifier on the feature-engineered dataset,
evaluates it, and saves the model artifact for deployment.

Usage:
    python train.py
    python train.py --features_path data/processed/churn_data_features.csv \
                    --model_dir     models \
                    --test_size     0.25 \
                    --random_state  24
"""

import argparse
import logging
import os

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe inside Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Business logic helpers
# ---------------------------------------------------------------------------

def get_rev_delta(
    pred: pd.DataFrame,
    cutoff: float = 0.5,
    discount: float = 0.2,
) -> float:
    """Revenue delta from offering a discount to customers with churn_probability >= cutoff."""
    pred = pred.copy()
    pred["discount_revenue"] = pred["basecase_revenue_after_churn"]
    pred.loc[pred["churn_probability"] >= cutoff, "discount_revenue"] = (
        pred["basecase_revenue"] * (1 - discount)
    )
    pred["revenue_delta"] = pred["discount_revenue"] - pred["basecase_revenue_after_churn"]
    return pred["revenue_delta"].sum()


def get_rev_delta_high_value(
    pred: pd.DataFrame,
    cutoff: float = 0.5,
    discount: float = 0.2,
    min_rev: float = 500,
) -> float:
    """Revenue delta targeting only high-value customers (basecase_revenue > min_rev)."""
    pred = pred.copy()
    pred["discount_revenue"] = pred["basecase_revenue_after_churn"]
    mask = (pred["churn_probability"] >= cutoff) & (pred["basecase_revenue"] > min_rev)
    pred.loc[mask, "discount_revenue"] = pred["basecase_revenue"] * (1 - discount)
    pred["revenue_delta_higher"] = pred["discount_revenue"] - pred["basecase_revenue_after_churn"]
    return pred["revenue_delta_higher"].sum()


# ---------------------------------------------------------------------------
# Plot helpers  (all saved to disk — no plt.show() calls)
# ---------------------------------------------------------------------------

def save_confusion_matrix(y_test, y_pred, output_dir: str) -> None:
    import seaborn as sns
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        pd.DataFrame(cm),
        annot=True, cmap="YlGnBu", fmt="g",
        xticklabels=["Not Churn", "Churn"],
        yticklabels=["Not Churn", "Churn"],
        ax=ax,
    )
    ax.set_title("Random Forest — Confusion Matrix")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Confusion matrix saved → %s", path)


def save_roc_curve(y_test, y_prob, auc: float, output_dir: str) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, linewidth=2, color="red", label=f"Random Forest (AUC={auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Random Baseline")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — Random Forest", fontsize=14)
    plt.legend(prop={"size": 11}, loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("ROC curve saved → %s", path)


def save_feature_importance(model, feature_names, output_dir: str) -> pd.DataFrame:
    fi = (
        pd.DataFrame({"features": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    # Chart
    fi_plot = fi.sort_values("importance", ascending=True)
    plt.figure(figsize=(14, 24))
    plt.barh(range(len(fi_plot)), fi_plot["importance"], color="steelblue", align="center")
    plt.yticks(range(len(fi_plot)), fi_plot["features"])
    plt.xlabel("Importance")
    plt.title("Random Forest — Feature Importances", fontsize=14)
    plt.tight_layout()
    path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Feature importance chart saved → %s", path)

    # CSV
    csv_path = os.path.join(output_dir, "feature_importance.csv")
    fi.to_csv(csv_path, index=False)
    log.info("Feature importance CSV saved → %s", csv_path)
    return fi


def save_revenue_tradeoff(test_data: pd.DataFrame, output_dir: str) -> None:
    rev_deltas = pd.Series({
        cutoff: get_rev_delta(test_data, cutoff=cutoff)
        for cutoff in np.arange(0, 1, 0.01)
    })
    max_cutoff = rev_deltas.idxmax()

    plt.figure(figsize=(12, 6))
    rev_deltas.plot(color="steelblue", linewidth=2)
    plt.scatter(max_cutoff, rev_deltas.loc[max_cutoff], s=150, c="orange",
                zorder=5, label=f"Optimal cut-off: {max_cutoff:.2f}")
    plt.hlines(0, 0, 1, colors="red", linestyles="--", linewidth=1.5, label="Break-even")
    plt.xlabel("Churn Probability Cut-off", fontsize=12)
    plt.ylabel("Revenue Delta ($)", fontsize=12)
    plt.title("Revenue Delta vs Churn Probability Cut-off", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "revenue_tradeoff.png")
    plt.savefig(path, dpi=120)
    plt.close()
    log.info(
        "Revenue tradeoff saved → %s  |  optimal cut-off=%.2f  delta=$%.2f",
        path, max_cutoff, rev_deltas.loc[max_cutoff],
    )


def save_calibration_plot(y_true, y_prob, output_dir: str) -> None:
    fig = plt.figure(figsize=(10, 10))
    ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
    ax2 = plt.subplot2grid((3, 1), (2, 0))
    ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    frac_pos, mean_pred = calibration_curve(y_true=y_true, y_prob=y_prob, n_bins=10)
    ax1.plot(mean_pred, frac_pos, "s-", label="Random Forest")
    ax2.hist(y_prob, range=(0, 1), bins=10, color="darkorange", histtype="step", lw=2)
    ax1.set_ylabel("Fraction of Positives")
    ax1.set_ylim([-0.05, 1.05])
    ax1.legend(loc="lower right")
    ax1.set_title("Calibration Plot (Reliability Curve)")
    ax2.set_xlabel("Mean Predicted Value")
    ax2.set_ylabel("Count")
    plt.tight_layout()
    path = os.path.join(output_dir, "calibration_plot.png")
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Calibration plot saved → %s", path)


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def run_training(
    features_path: str,
    model_dir: str,
    test_size: float,
    random_state: int,
) -> None:

    artifacts_dir = os.path.join(model_dir, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    # ── 1. Load data ─────────────────────────────────────────────────────────
    log.info("Loading features from %s", features_path)
    df = pd.read_csv(features_path)
    log.info("Dataset shape: %s", df.shape)

    # ── 2. Prepare X / y ─────────────────────────────────────────────────────
    X = df.drop(columns=["id", "churn"])
    y = df["churn"]
    log.info("Features: %d  |  Churn rate: %.2f%%", X.shape[1], y.mean() * 100)

    # ── 3. SMOTE ─────────────────────────────────────────────────────────────
    log.info("Applying SMOTE to balance classes...")
    sm = SMOTE(random_state=random_state)
    X_bal, y_bal = sm.fit_resample(X, y)
    log.info(
        "Post-SMOTE — class 0: %d  class 1: %d",
        (y_bal == 0).sum(), (y_bal == 1).sum(),
    )

    # ── 4. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_bal, y_bal, test_size=test_size, random_state=random_state
    )
    log.info("Train: %d  |  Test: %d", len(X_train), len(X_test))

    # ── 5. Train Random Forest ────────────────────────────────────────────────
    log.info("Training Random Forest...")
    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    log.info("Training complete.")

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)

    log.info("\n%s", classification_report(y_test, y_pred))
    log.info("AUC — Random Forest: %.4f", auc)

    save_confusion_matrix(y_test, y_pred, artifacts_dir)
    save_roc_curve(y_test, y_prob, auc, artifacts_dir)
    fi = save_feature_importance(model, X.columns, artifacts_dir)

    log.info("\nTop 10 Features:\n%s", fi.head(10).to_string(index=False))

    # ── 7. Business revenue analysis ─────────────────────────────────────────
    log.info("Running business revenue discount analysis...")
    test_data = X_test.reset_index(drop=True).copy()
    test_data["churn"]            = y_pred.tolist()
    test_data["churn_probability"]= y_prob.tolist()

    test_data["basecase_revenue"] = (
        (np.power(10, test_data["forecast_cons_12m"]) + 1)
        * test_data["forecast_price_energy_off_peak"]
        + (np.power(10, test_data["forecast_meter_rent_12m"]) + 1)
    )
    test_data["basecase_revenue_after_churn"] = (
        test_data["basecase_revenue"] * (1 - 0.919 * test_data["churn"])
    )

    save_revenue_tradeoff(test_data, artifacts_dir)
    save_calibration_plot(
        y_true=pd.DataFrame(y_test).reset_index(drop=True)["churn"],
        y_prob=y_prob,
        output_dir=artifacts_dir,
    )

    # Save predictions CSV
    pred_path = os.path.join(artifacts_dir, "predicted_data.csv")
    test_data.to_csv(pred_path, index=False)
    log.info("Predictions saved → %s", pred_path)

    # ── 8. Save model ─────────────────────────────────────────────────────────
    model_path = os.path.join(model_dir, "random_forest_churn.pkl")
    joblib.dump(model, model_path)
    log.info("Model saved → %s", model_path)

    # ── 9. Summary ────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("  Model     : Random Forest")
    log.info("  AUC       : %.4f", auc)
    log.info("  Top Feature: %s", fi.iloc[0]["features"])
    log.info("  Saved to  : %s", model_path)
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="BCG Churn — Random Forest Training")
    p.add_argument(
        "--features_path",
        default="data/processed/churn_data_features.csv",
        help="Path to feature-engineered CSV",
    )
    p.add_argument(
        "--model_dir",
        default="models",
        help="Directory to save model and artifacts",
    )
    p.add_argument("--test_size",     type=float, default=0.25, help="Test split fraction")
    p.add_argument("--random_state",  type=int,   default=24,   help="Random seed")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        features_path=args.features_path,
        model_dir=args.model_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
