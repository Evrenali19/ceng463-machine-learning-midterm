"""Default (PROVISIONAL, NOT APPROVED) multi-criteria configuration and the qualitative rubric (D-043).

The JSON written from ``default_config()`` is the student-editable file
``results/07_robustness_model_selection/model_selection/model_selection_config.json``. Once it exists, Phase 7A
never overwrites it: the student's edits (values and approval flags) are kept and validated on every run.
"""

from __future__ import annotations

RUBRIC = {
    "interpretability": {
        "direction": "higher score = easier for a person to inspect the model's decision logic",
        "assignment_rule": "The level is a judgment about how the decision mechanism can be inspected. Counts such as "
                           "leaves, coefficients or neighbours are technical measurements (model_size_proxies.csv); "
                           "they are reported separately and enter the level only through the thresholds stated in "
                           "the descriptors.",
        "levels": {
            5: "The complete decision function can be read from a handful of parameters or rules: a single tree "
               "with at most 15 leaves, or a linear model with few non-zero weights.",
            4: "The complete decision function is directly inspectable but sizeable: a linear model with one weight "
               "per one-hot column, or a single tree with more than 15 leaves (tens of leaves); every prediction "
               "can be traced exactly through the stored weights or one root-to-leaf path.",
            3: "No global model; each prediction is explained by a stored, instance-based procedure (e.g. listing "
               "the neighbouring training rows and their vote weights). The explanation names training rows, not "
               "per-feature contributions, and the listed rows may not be unique when several training rows are "
               "at exactly the same distance (equal-distance ties).",
            2: "Ensemble: each prediction aggregates many trees; global behaviour is available only through "
               "post-hoc summaries (importances, partial dependence).",
            1: "Neither global nor local decision logic can be inspected without additional post-hoc models.",
        },
    },
    "implementation_complexity": {
        "direction": "higher score = SIMPLER to implement, deploy and maintain (lower complexity)",
        "assignment_rule": "The level is a judgment assigned by the model's structure: single estimator vs ensemble, "
                           "and what inference needs. Artifact size and fit / predict times are technical "
                           "measurements reported separately (model_size_proxies.csv, timing tables). They do not "
                           "determine the level; training and inference cost are separate criteria.",
        "levels": {
            5: "Single standard estimator in the shared preprocessing pipeline; prediction is a closed-form "
               "computation (dot product or one tree traversal); no training data needed at inference.",
            4: "Single standard estimator whose prediction needs a large stored structure (e.g. the full training "
               "matrix) or a search over the training rows at inference time.",
            3: "Ensemble of many standard trees in the shared pipeline (bagged or boosted); more components to "
               "version, monitor and reproduce; each prediction aggregates many trees. Applies regardless of the "
               "artifact size.",
            2: "Requires components beyond the standard pipeline (custom code, extra services or calibration steps).",
            1: "Requires substantial custom infrastructure.",
        },
    },
}

# Measurable facts shown next to each provisional score (from the saved artifacts; see model_size_proxies.csv).
PROVISIONAL_SCORES = {
    "interpretability": {
        "logistic_regression": (4, "68 one-hot coefficients + intercept (all non-zero); rubric level 4 descriptor"),
        "knn": (3, "stores the 7,731 x 68 training matrix; a prediction = distance-weighted vote of 21 neighbours; level 3"),
        "decision_tree": (4, "one tree, depth 9, 24 leaves; level 4 descriptor"),
        "random_forest": (2, "100 trees, 43,393 leaves in total; level 2 descriptor"),
        "gradient_boosting": (2, "400 trees of depth <= 3, 3,198 leaves in total; level 2 descriptor"),
    },
    "implementation_complexity": {
        "logistic_regression": (5, "7 kB artifact; dot product at inference; level 5 descriptor"),
        "knn": (4, "4.3 MB artifact containing the training matrix; brute-force distance search at inference; level 4"),
        "decision_tree": (5, "11 kB artifact; one tree traversal at inference; level 5 descriptor"),
        "random_forest": (3, "7.0 MB artifact, 100 trees; level 3 descriptor"),
        "gradient_boosting": (3, "0.5 MB artifact, 400 sequential trees; level 3 descriptor"),
    },
}


def default_config() -> dict:
    w = round(1 / 6, 12)
    weights = {"performance": w, "robustness": w, "interpretability": w, "training_cost": w, "inference_cost": w}
    weights["implementation_complexity"] = round(1 - sum(weights.values()), 12)
    return {
        "status": "PROVISIONAL - assistant placeholder values; NOT approved by the student. Do not treat as a decision.",
        "how_to_approve": "Edit the weights / scores below, set the three approval flags to true, fill approved_by and "
                          "approved_date, then run `python -m src.run_phase7a --stage selection` (re-scores from the "
                          "saved evidence, re-runs the sensitivity analysis and rewrites the pre-test freeze manifest).",
        "approval": {"criteria_weights_approved": False, "qualitative_scores_approved": False,
                     "normalization_and_rule_approved": False, "approved_by": None, "approved_date": None,
                     "notes": ""},
        "criteria": {
            "performance": {"weight": weights["performance"], "direction": "higher is better",
                            "sub_weights": {"cv_macro_f1_mean": 0.25, "cv_accuracy_mean": 0.25,
                                            "val_macro_f1": 0.25, "val_accuracy": 0.25, "val_phishing_recall": 0.0},
                            "note": "val_phishing_recall is supplementary (sub-weight 0 by default)"},
            "robustness": {"weight": weights["robustness"], "direction": "higher is better",
                           "metric": "RS_macro_f1",
                           "note": "mean Macro-F1 change over 5/10/20 % missingness (D-041); closer to 0 = smaller drop"},
            "interpretability": {"weight": weights["interpretability"], "direction": "higher is better",
                                 "type": "qualitative rubric 1-5"},
            "training_cost": {"weight": weights["training_cost"], "direction": "lower is better",
                              "metric": "fit_time_s_median", "transform": "log10"},
            "inference_cost": {"weight": weights["inference_cost"], "direction": "lower is better",
                               "metric": "predict_time_s_median", "transform": "log10"},
            "implementation_complexity": {"weight": weights["implementation_complexity"],
                                          "direction": "higher rubric score is better (5 = simplest)",
                                          "type": "qualitative rubric 1-5"},
        },
        "normalization": "minmax",
        "qualitative_scores": {
            q: {k: {"score": s, "status": "PROVISIONAL (assistant, not approved)", "facts_used": f}
                for k, (s, f) in d.items()} for q, d in PROVISIONAL_SCORES.items()},
        "tie_break": ["|score difference| < 1e-9", "higher CV Macro-F1", "lower median inference time",
                      "candidate order (LR, k-NN, DT, RF, GB)"],
    }
