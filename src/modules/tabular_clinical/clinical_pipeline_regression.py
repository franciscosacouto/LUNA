import os
import numpy as np
import pandas as pd
import warnings
import pickle

# Survival Modeling Frameworks (All Curve-Compatible)
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.base import clone

# Validation Metrics
from sksurv.metrics import cumulative_dynamic_auc, brier_score, concordance_index_censored
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# Suppress warnings
warnings.filterwarnings('ignore')

# ================== HYPERPARAMETER SEARCH CONFIG ==================
# Inner model selection uses k-fold CV on the TRAIN split only (val stays held
# out for cross-architecture winner selection). The search is randomized with a
# fixed budget so the wide RFE grid does not blow up compute or overfit the
# selection step. See _make_search / build_param_grid_with_selectors.
RANDOM_STATE = 42
INNER_CV_SPLITS = 5      # k-fold folds for hyperparameter selection
N_ITER_SEARCH = 30       # sampled configurations per model (RandomizedSearchCV)

def _make_search(pipe, param_grid, cv):
    """Randomized search with a capped budget, shared by all model fitters."""
    return RandomizedSearchCV(
        pipe, param_grid,
        n_iter=N_ITER_SEARCH,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        error_score=np.nan,   # a degenerate CV fold shouldn't kill the whole search
    )

# ================== DATA PREPARATION UTILITY ==================

def prepare_survival_target(df_main, df_target):
    """
    Formats the target properties into a structured array
    explicitly required by scikit-survival objects.
    """
    merged = df_main[['pid', 'label']].merge(df_target[['pid', 'fup_days']], on='pid', how='inner')
    merged['label'] = merged['label'].astype(bool)
    merged['fup_days'] = merged['fup_days'].clip(lower=1)  # Survival times must be > 0

    y_surv = np.empty(len(merged), dtype=[('event', 'bool'), ('time', 'float')])
    y_surv['event'] = merged['label'].values
    y_surv['time'] = merged['fup_days'].values
    return y_surv

# ================== FEATURE SELECTION GRID BUILDER ==================

def _candidate_counts(n_features, anchors, fractions):
    """
    Builds a sorted list of feature-count candidates that scales with the
    dataset width: fixed absolute anchors plus fractions of n_features,
    deduplicated and clipped to the valid (0, n_features) range.
    """
    counts = {k for k in anchors if 0 < k < n_features}
    counts |= {int(round(n_features * f)) for f in fractions}
    counts = sorted(k for k in counts if 0 < k < n_features)
    return counts if counts else [max(1, n_features - 1)]

def build_param_grid_with_selectors(model_param_grid, rfe_estimator, n_features):
    """
    Expands a model-only param grid into two alternatives for the pipeline's
    'selector' step: no reduction (passthrough) and supervised RFE. Both (plus
    the model's own hyperparameters) are searched jointly by the inner k-fold
    CV, so whichever combination generalizes best is what gets used.

    PCA is intentionally excluded: it is unsupervised (keeps directions of max
    feature variance, not max prognostic signal), so on this survival task it
    tends to discard predictive low-variance variables and hurt performance.

    RFE candidate counts scale with n_features so the search can keep a
    substantial subset (e.g. ~100+ of ~225 features) rather than collapsing to
    a handful.
    """
    rfe_n_features = _candidate_counts(
        n_features,
        anchors=(10, 25, 50, 100, 150),
        fractions=(0.1, 0.25, 0.5, 0.75, 0.9),
    )

    return [
        dict(model_param_grid, selector=['passthrough']),
        dict(model_param_grid, selector=[RFE(estimator=rfe_estimator, step=0.2)],
             selector__n_features_to_select=rfe_n_features),
    ]

def describe_selector(best_params):
    """
    Turns the winning search 'selector' choice into a readable label,
    e.g. 'none', 'PCA(n=10)', or 'RFE(k=5)', so the printed summaries show
    which feature-selection technique was actually picked.
    """
    selector = best_params.get('selector', 'passthrough')
    if selector == 'passthrough':
        return 'none'
    if isinstance(selector, PCA):
        return f"PCA(n={best_params.get('selector__n_components', '?')})"
    if isinstance(selector, RFE):
        return f"RFE(k={best_params.get('selector__n_features_to_select', '?')})"
    return type(selector).__name__

# ================== SURVIVAL MODEL FITTERS ==================

def fit_rsf(X, y_surv, cv):
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', 'passthrough'),
        ('model', RandomSurvivalForest(random_state=42, n_jobs=-1))
    ])
    model_param_grid = {
        'model__n_estimators': [100, 200, 400],
        'model__max_depth': [3, 5, 7, None],
        'model__min_samples_leaf': [1, 5, 15]
    }
    rfe_estimator = RandomSurvivalForest(random_state=42, n_estimators=50, n_jobs=-1)
    param_grid = build_param_grid_with_selectors(model_param_grid, rfe_estimator, X.shape[1])
    return _make_search(pipe, param_grid, cv).fit(X, y_surv)

def fit_gradient_boosting_survival(X, y_surv, cv):
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', 'passthrough'),
        ('model', GradientBoostingSurvivalAnalysis(loss='coxph', random_state=42))
    ])
    model_param_grid = {
        'model__n_estimators': [100, 200, 400],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__max_depth': [2, 3, 5],
        'model__subsample': [0.8, 1.0]
    }
    rfe_estimator = GradientBoostingSurvivalAnalysis(loss='coxph', random_state=42, n_estimators=50)
    param_grid = build_param_grid_with_selectors(model_param_grid, rfe_estimator, X.shape[1])
    return _make_search(pipe, param_grid, cv).fit(X, y_surv)

def fit_cox_ph(X, y_surv, cv):
    # Standard scaling is critical for stable linear partial-likelihood convergence
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', 'passthrough'),
        ('model', CoxnetSurvivalAnalysis(l1_ratio=0.5, fit_baseline_model=True))  # Unpenalized baseline Cox
    ])
    model_param_grid = {
        'model__alphas': [[0.5], [0.1], [0.05], [0.01], [0.005], [0.001], [0.0005]],
        'model__l1_ratio': [0.1, 0.5, 0.9]
    }
    # Ridge-regularized CoxPH gives a clean 1D coef_ for stable RFE ranking
    rfe_estimator = CoxPHSurvivalAnalysis(alpha=1.0)
    param_grid = build_param_grid_with_selectors(model_param_grid, rfe_estimator, X.shape[1])
    return _make_search(pipe, param_grid, cv).fit(X, y_surv)

def fit_cox_net(X, y_surv, cv):
    # fit_baseline_model=True is REQUIRED to extract survival probability curves later
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', 'passthrough'),
        ('model', CoxnetSurvivalAnalysis(l1_ratio=0.5, fit_baseline_model=True))
    ])
    model_param_grid = {
        'model__n_alphas': [50, 100, 200],
        'model__l1_ratio': [0.1, 0.5, 0.9]
    }
    rfe_estimator = CoxPHSurvivalAnalysis(alpha=1.0)
    param_grid = build_param_grid_with_selectors(model_param_grid, rfe_estimator, X.shape[1])
    return _make_search(pipe, param_grid, cv).fit(X, y_surv)

SURVIVAL_MODELS = {
    "random_survival_forest": fit_rsf,
    "gradient_boosting_survival": fit_gradient_boosting_survival,
    "cox_ph": fit_cox_ph,
    "cox_net": fit_cox_net
}

# ================== LONGITUDINAL CURVE EXPORTER ==================

def save_survival_curves(model, X_test, test_pids, output_path):
    """
    Extracts and exports full step curves over longitudinal time intervals.
    """
    try:
        survival_funcs = model.predict_survival_function(X_test)
        time_points = survival_funcs[0].x
        curves_data = {"time": time_points}

        for i, pid in enumerate(test_pids):
            curves_data[f"pid_{pid}"] = survival_funcs[i].y

        curves_df = pd.DataFrame(curves_data)
        curves_df.to_csv(output_path, index=False)
        print(f"📈 Full longitudinal curves saved to: {output_path}")
    except AttributeError:
        print("⚠️ This model type does not natively generate step survival curve functions.")

# ================== MAIN PROCESSING PIPELINE ==================

def main(folder=r'/nas-ctm01/homes/fmferreira/LUNA/results/clinical_models/after_diagnosis/regression'):
    path_features = r'/nas-ctm01/homes/fmferreira/LUNA/Data/Luna_afterdiagnosis.csv'
    path_target = r'/nas-ctm01/homes/fmferreira/LUNA/Data/luna_outcomes_labels_lastyear.csv'
    splits_path = r'/nas-ctm01/homes/fmferreira/LUNA/Data/luna_outcomes_splits.csv'
    os.makedirs(folder, exist_ok=True)

    # Load Core Source Dataframes
    features_df = pd.read_csv(path_features)
    df_target = pd.read_csv(path_target).rename(columns={'fup_days_new': 'fup_days'})
    splits_df = pd.read_csv(splits_path)
    meta_df = splits_df.merge(
        df_target[['pid', 'finaldeathlc']].rename(columns={'finaldeathlc': 'label'}),
        on='pid', how='inner'
    )

    # Merge splits data with features, dropping row items containing structural NaNs
    d1 = features_df.merge(meta_df, on="pid").dropna()

    # Establish feature lists by excluding target and tracking columns
    drop_meta = ["pid", "split_fold_1", "split_fold_2", "split_fold_3", "label"]
    features = [c for c in d1.columns if c not in drop_meta]

    # Milestone target configuration for time-dependent evaluations (5 years = 1825 days)
    target_time_5y = np.array([1825.0])
    target_years = np.linspace(365.25,1825, 5)


    fold_summary_records = []

    # OUTER LOOP: Train and isolate folds independently to enforce complete leakage containment
    for fold_col in ["split_fold_1", "split_fold_2", "split_fold_3"]:
        print(f"\n=================== EXECUTING OUTER LOOP: {fold_col.upper()} ===================")

        # Segment arrays based strictly on the current fold tracking context
        train_df = d1[d1[fold_col] == "train"].reset_index(drop=True)
        val_df = d1[d1[fold_col] == "val"].reset_index(drop=True)
        test_df = d1[d1[fold_col] == "test"].reset_index(drop=True)

        # Combine train/validation blocks for refitting the winning model before
        # test-set reporting (train+val is all non-test data available).
        d1_train = pd.concat([train_df, val_df]).reset_index(drop=True)

        # Inner hyperparameter selection: k-fold CV over the TRAIN split ONLY.
        # This replaces the old single (train, val) split — averaging over k folds
        # sharply reduces the variance of the "best config" choice, so the search
        # overfits the selection step far less. The val set is deliberately kept
        # OUT of this CV so it stays an independent holdout for winner selection.
        inner_cv = KFold(n_splits=INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        # Generate target structures matching split indexes
        y_surv_train = prepare_survival_target(d1_train, df_target)
        y_surv_test = prepare_survival_target(test_df, df_target)
        test_pids = test_df["pid"].values

        # Train-only / val-only targets, used to score each candidate model
        # out-of-sample for the cross-architecture winner selection below.
        y_surv_train_only = prepare_survival_target(train_df, df_target)
        y_surv_val = prepare_survival_target(val_df, df_target)
        X_val_eval = val_df[features]

        all_results = []
        best_val_c_index = -1
        best_model_obj = None
        best_model_name = ""
        best_result_entry = None
        best_val_model = None
        best_val_risk = None
        best_val_prob_alive_5y = None

        # Sub-loop traversing different model architectures
        for model_name, fit_func in SURVIVAL_MODELS.items():
            print(f"⏱️ Training {model_name}...")
            try:
                # Select hyperparameters by k-fold CV on TRAIN only. The resulting
                # best_estimator_ is fit on train only → its val predictions are
                # genuinely out-of-sample for winner selection.
                gs = fit_func(train_df[features], y_surv_train_only, inner_cv)
                val_model = gs.best_estimator_

                # Refit the chosen configuration on train+val for test reporting &
                # downstream fusion export (use all non-test data for the final model).
                test_model = clone(gs.best_estimator_).fit(d1_train[features], y_surv_train)
                X_test_eval = test_df[features]

                # Predict standardized continuous risk scores (Higher score = Higher Risk)
                risk_scores = test_model.predict(X_test_eval)

                # 1. Global Concordance Index via native sksurv function
                c_index = concordance_index_censored(y_surv_test['event'], y_surv_test['time'], risk_scores)[0]

                # 2. Time-Dependent AUC (Evaluated at precisely Day 1825)
                va_auc, _ = cumulative_dynamic_auc(y_surv_train, y_surv_test, risk_scores, target_years)
                td_auc_5y = np.mean(va_auc)

                # 3. Time-Dependent Brier Score & True Calibrated Probabilities
                surv_funcs = test_model.predict_survival_function(X_test_eval)
                prob_survival_5y = np.array([fn(1825.0) for fn in surv_funcs])

                _, b_score = brier_score(y_surv_train, y_surv_test, prob_survival_5y, target_time_5y)
                brier_score_5y = b_score[0]

                # ------------------------------------------------------------------
                # FIXED-POINT 5-YEAR EVALUATION BLOCK (Accuracy, Precision, Recall)
                # ------------------------------------------------------------------
                true_event_before_5y = y_surv_test['event'] & (y_surv_test['time'] <= 1825.0)
                true_survived_past_5y = y_surv_test['time'] > 1825.0
                evaluable_mask = true_event_before_5y | true_survived_past_5y

                acc_5y, prec_5y, rec_5y, static_auc_5y = np.nan, np.nan, np.nan, np.nan

                if evaluable_mask.sum() > 0:
                    y_true_5y = true_event_before_5y[evaluable_mask].astype(int)
                    y_prob_5y = 1.0 - prob_survival_5y[evaluable_mask] # Probability of event occurring before 5y
                    y_pred_5y = (y_prob_5y >= 0.5).astype(int)

                    acc_5y = accuracy_score(y_true_5y, y_pred_5y)
                    prec_5y = precision_score(y_true_5y, y_pred_5y, zero_division=0)
                    rec_5y = recall_score(y_true_5y, y_pred_5y, zero_division=0)
                    try:
                        static_auc_5y = roc_auc_score(y_true_5y, y_prob_5y)
                    except ValueError:
                        static_auc_5y = 0.5

                # ------------------------------------------------------------------
                # OUT-OF-SAMPLE VALIDATION METRICS (train-only fit)
                # val_model = gs.best_estimator_ is fit on train only and val was
                # held out of the inner CV, so these are true out-of-sample scores.
                # Used to pick the winning architecture below — the test set must
                # stay untouched by model-selection decisions.
                # ------------------------------------------------------------------
                val_risk = val_model.predict(X_val_eval)
                val_c_index = concordance_index_censored(y_surv_val['event'], y_surv_val['time'], val_risk)[0]
                val_auc_arr, _ = cumulative_dynamic_auc(y_surv_train_only, y_surv_val, val_risk, target_years)
                val_td_auc_5y = np.mean(val_auc_arr)
                val_surv_funcs = val_model.predict_survival_function(X_val_eval)
                val_prob_alive_5y = np.array([fn(1825.0) for fn in val_surv_funcs])
                _, val_b_score = brier_score(y_surv_train_only, y_surv_val, val_prob_alive_5y, target_time_5y)
                val_brier_score_5y = val_b_score[0]

                # Pack metrics for summary tables
                result_entry = {
                    "model": model_name,
                    "feature_selection": describe_selector(gs.best_params_),
                    "c_index": c_index,
                    "td_auc_5y": td_auc_5y,
                    "brier_score_5y": brier_score_5y,
                    "accuracy_5y": acc_5y,
                    "precision_5y": prec_5y,
                    "recall_5y": rec_5y,
                    "static_auc_5y": static_auc_5y,
                    "roc_auc":static_auc_5y,
                    "val_c_index": val_c_index,
                    "val_td_auc_5y": val_td_auc_5y,
                    "val_brier_score_5y": val_brier_score_5y,
                    "best_params": gs.best_params_
                }
                all_results.append(result_entry)

                # Keep track of the winner (by out-of-sample validation C-index)
                # for the late fusion export phase
                if val_c_index > best_val_c_index:
                    best_val_c_index = val_c_index
                    best_model_obj = test_model          # train+val fit → for test export
                    best_model_name = model_name
                    best_result_entry = result_entry
                    best_val_model = val_model
                    best_val_risk = val_risk
                    best_val_prob_alive_5y = val_prob_alive_5y

            except Exception as e:
                print(f"❌ Failed processing for model {model_name}: {e}")

        # Save Metrics Summary Ranking Sheet for the fold block
        summary = pd.DataFrame(all_results).sort_values(by="val_c_index", ascending=False)
        summary.to_csv(os.path.join(folder, f"TRUE_SURVIVAL_RANKING_{fold_col}.csv"), index=False)
        print(f"\n--- Results Summary for {fold_col.upper()} ---")
        columns_to_show = ["model", "feature_selection", "val_c_index", "val_td_auc_5y",
                            "val_brier_score_5y", "c_index", "td_auc_5y", "accuracy_5y",
                            "precision_5y", "recall_5y", "brier_score_5y", "roc_auc"]
        print(summary[columns_to_show].to_string(index=False))

        # ================== EXPORT ADVANCED LATE FUSION FIELD MATRICES ==================
        if best_model_obj is not None:
            print(f"🥇 Winner Identified for {fold_col}: {best_model_name} "
                  f"[feature selection: {best_result_entry['feature_selection']}] "
                  f"(Val C-Index: {best_val_c_index:.4f})")
            X_test_final = test_df[features]

            # Standardized final risks and true calibrated probabilities
            final_risk = best_model_obj.predict(X_test_final)
            surv_funcs_final = best_model_obj.predict_survival_function(X_test_final)
            prob_alive_5y = np.array([fn(1825.0) for fn in surv_funcs_final])

            # Save full step curves file for downstream continuous curve blending
            curves_path = os.path.join(folder, f"best_survival_curves_{fold_col}.csv")
            save_survival_curves(best_model_obj, X_test_final, test_pids, curves_path)

            # Re-compute mask to flag evaluable patients for late fusion steps
            true_event_before_5y = y_surv_test['event'] & (y_surv_test['time'] <= 1825.0)
            true_survived_past_5y = y_surv_test['time'] > 1825.0
            evaluable_mask = true_event_before_5y | true_survived_past_5y

            # --- EXTRACT SEMI/NON-PARAMETRIC UNDERLYING CURVE COEFFICIENTS ---
            # This replaces the Weibull (shape, scale) parameters for these architectures
            underlying_model = best_model_obj.named_steps['model']

            # Base data container for coefficients
            fusion_export_df = pd.DataFrame({
                'pid': test_pids,
                'clinical_risk': final_risk,               # Acts like the linear predictor/hazard scale
                'clinical_surv_prob_5y': prob_alive_5y,    # Aligned 5-year mark probability
                'time': y_surv_test['time'],
                'event': y_surv_test['event'].astype(int),
                'evaluable_at_5y': evaluable_mask.astype(int)
            })

            # Append model-specific mathematical curve parameters
            if best_model_name in ['cox_ph', 'cox_net']:
                # For Cox models, survival profile = baseline_survival(t) ^ exp(risk)
                # We save the individual baseline hazard multiplier for absolute alignment
                baseline_hazard_ratio = np.exp(final_risk)
                fusion_export_df['baseline_hazard_multiplier'] = baseline_hazard_ratio

                # Export the unique baseline survival curve steps to a secondary file for reconstruction
                if hasattr(underlying_model, "baseline_survival_"):
                    base_surv = underlying_model.baseline_survival_
                    base_df = pd.DataFrame({'time': base_surv.x, 'baseline_survival': base_surv.y})
                    base_df.to_csv(os.path.join(folder, f"baseline_survival_steps_{fold_col}.csv"), index=False)

            elif best_model_name in ['random_survival_forest', 'gradient_boosting_survival']:
                # Tree-based models map directly to non-linear risk pools.
                # We export the predicted cumulative hazard at the 5-year mark as an alternative parameter
                cum_haz_funcs = best_model_obj.predict_cumulative_hazard_function(X_test_final)
                cum_haz_5y = np.array([fn(1825.0) for fn in cum_haz_funcs])
                fusion_export_df['cum_hazard_param_5y'] = cum_haz_5y

            # Export aligned parameters required for downstream decision-level Late Fusion scripts
            export_path = os.path.join(folder, f"best_clinical_fusion_parameters_{fold_col}.csv")
            fusion_export_df.to_csv(export_path, index=False)
            print(f"📦 Advanced Fusion Parametric Matrices exported to: {export_path}")

            # Validation-set predictions for late fusion weight selection, reusing the
            # train-only fit already scored during winner selection above (out-of-sample).
            val_model = best_val_model
            val_risk = best_val_risk
            prob_alive_5y_val = best_val_prob_alive_5y

            print(f"   [VAL] C-Index: {best_result_entry['val_c_index']:.4f} | "
                  f"AUC@5y: {best_result_entry['val_td_auc_5y']:.4f} | "
                  f"Brier@5y: {best_result_entry['val_brier_score_5y']:.4f}")

            fold_summary_records.append({
                'fold': fold_col,
                'best_model': best_model_name,
                'feature_selection': best_result_entry['feature_selection'],
                'test_c_index': best_result_entry['c_index'],
                'test_td_auc_5y': best_result_entry['td_auc_5y'],
                'test_brier_5y': best_result_entry['brier_score_5y'],
                'val_c_index': best_result_entry['val_c_index'],
                'val_td_auc_5y': best_result_entry['val_td_auc_5y'],
                'val_brier_5y': best_result_entry['val_brier_score_5y'],
            })

            val_export_df = pd.DataFrame({
                'pid':                 val_df["pid"].values,
                'clinical_risk':       val_risk,
                'clinical_surv_prob_5y': prob_alive_5y_val,
                'time':                y_surv_val['time'],
                'event':               y_surv_val['event'].astype(int),
            })
            val_export_path = os.path.join(folder, f"val_clinical_fusion_parameters_{fold_col}.csv")
            val_export_df.to_csv(val_export_path, index=False)
            print(f"📦 Validation fusion parameters exported to: {val_export_path}")

            # Export optimal trained serialized object (Crucial: contains full tree geometries/baselines)
            with open(os.path.join(folder, f"best_survival_model_{fold_col}.pkl"), "wb") as f:
                pickle.dump(best_model_obj, f)
        else:
            print(f"❌ Structural training failure: No winning model recorded for fold {fold_col}.")

    # ================== CROSS-FOLD SUMMARY ==================
    if fold_summary_records:
        summary_df = pd.DataFrame(fold_summary_records)
        print("\n" + "=" * 65)
        print("CROSS-FOLD SUMMARY (per fold)")
        print("=" * 65)
        print(summary_df.to_string(index=False))

        avg = summary_df[['test_c_index', 'test_td_auc_5y', 'test_brier_5y',
                          'val_c_index', 'val_td_auc_5y', 'val_brier_5y']].mean()
        std = summary_df[['test_c_index', 'test_td_auc_5y', 'test_brier_5y',
                          'val_c_index', 'val_td_auc_5y', 'val_brier_5y']].std()

        print(f"\nAverage Test C-Index  : {avg['test_c_index']:.4f} ± {std['test_c_index']:.4f}")
        print(f"Average Test AUC@5y   : {avg['test_td_auc_5y']:.4f} ± {std['test_td_auc_5y']:.4f}")
        print(f"Average Test Brier@5y : {avg['test_brier_5y']:.4f} ± {std['test_brier_5y']:.4f}")
        print(f"Average Val  C-Index  : {avg['val_c_index']:.4f} ± {std['val_c_index']:.4f}")
        print(f"Average Val  AUC@5y   : {avg['val_td_auc_5y']:.4f} ± {std['val_td_auc_5y']:.4f}")
        print(f"Average Val  Brier@5y : {avg['val_brier_5y']:.4f} ± {std['val_brier_5y']:.4f}")

        avg_row = {'fold': 'AVERAGE', 'best_model': '-', 'feature_selection': '-', **avg.to_dict()}
        std_row = {'fold': 'STD', 'best_model': '-', 'feature_selection': '-', **std.to_dict()}
        full_summary = pd.concat([summary_df, pd.DataFrame([avg_row, std_row])], ignore_index=True)

        summary_path = os.path.join(folder, "CROSS_FOLD_SUMMARY.csv")
        full_summary.to_csv(summary_path, index=False)
        print(f"\n📊 Cross-fold summary saved → {summary_path}")


if __name__ == "__main__":
    main()
