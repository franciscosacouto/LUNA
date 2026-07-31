import argparse
import os
import numpy as np
import pandas as pd
import warnings
from sksurv.metrics import cumulative_dynamic_auc, brier_score, concordance_index_censored

warnings.filterwarnings('ignore')

_BASE = '/nas-ctm01/homes/fmferreira/LUNA/results/clinical_models'
_VALID_MODES = ('preclinical', 'after_diagnosis', 'full_information')

IMAGING_DIR = '/nas-ctm01/homes/fmferreira/LUNA/results/Imaging'
TARGET_DAYS = 1825.0
N_FOLDS     = 3


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=_VALID_MODES,
                        help='Clinical model type: preclinical | after_diagnosis | full_information')
    return parser.parse_args()


def load_fold(fold_id, split, clinical_dir):
    """
    split: 'val' or 'test'
    Clinical files: best_clinical_fusion_parameters_split_fold_{k}.csv  (test)
                    val_clinical_fusion_parameters_split_fold_{k}.csv    (val)
    Imaging files:  test_weibull_parameters_fold_{k}.csv                 (test)
                    val_weibull_parameters_fold_{k}.csv                  (val)
    """
    if split == 'test':
        clin_file = f'best_clinical_fusion_parameters_split_fold_{fold_id}.csv'
        img_file  = f'test_weibull_parameters_fold_{fold_id}.csv'
    else:
        clin_file = f'val_clinical_fusion_parameters_split_fold_{fold_id}.csv'
        img_file  = f'val_weibull_parameters_fold_{fold_id}.csv'

    clin = pd.read_csv(os.path.join(clinical_dir, clin_file))
    img  = pd.read_csv(os.path.join(IMAGING_DIR,  img_file))
    clin['pid'] = clin['pid'].astype(int)
    img['pid']  = img['pid'].astype(int)
    return pd.merge(clin, img, on='pid')


def ensemble_test(fold_data_list):
    """Average risk predictions across the 3 folds for the same 80 test patients."""
    combined = pd.concat(fold_data_list, ignore_index=True)
    return combined.groupby('pid', as_index=False).agg(
        clinical_risk        =('clinical_risk',        'mean'),
        clinical_surv_prob_5y=('clinical_surv_prob_5y','mean'),
        imaging_prob_5y      =('imaging_prob_5y',      'mean'),
        time                 =('time',                 'first'),
        event                =('event',                'first'),
    )


def make_surv_array(df):
    """Build sksurv structured array from event/time columns."""
    return np.array(
        list(zip(df['event'].astype(bool).values, df['time'].astype(float).values)),
        dtype=[('event', bool), ('time', float)]
    )


def fuse_and_score(df, weight_imaging, y_surv_ref):
    """Compute fused predictions and metrics.

    y_surv_ref: sksurv structured array from the reference (training) population,
                used for IPCW weights in AUC and Brier score — must match the
                clinical pipeline which passes d1_train (all non-test patients).
                For the val sweep we pass the 320 combined val patients;
                for the test evaluation we also pass val (best available proxy
                for the ~427-patient non-test pool used in the clinical pipeline).
    """
    df = df.copy()
    w_img  = weight_imaging
    w_clin = 1.0 - w_img

    df['clin_z'] = (df['clinical_risk']   - df['clinical_risk'].mean())   / (df['clinical_risk'].std()   + 1e-8)
    df['img_z']  = (df['imaging_prob_5y'] - df['imaging_prob_5y'].mean()) / (df['imaging_prob_5y'].std() + 1e-8)
    df['fused_risk']    = w_clin * df['clin_z'] + w_img * df['img_z']

    # fused survival probability (NOT death probability) required by sksurv brier_score
    df['fused_surv_5y'] = 1.0 - (w_clin * (1.0 - df['clinical_surv_prob_5y']) + w_img * df['imaging_prob_5y'])

    y_surv_test = make_surv_array(df)

    # C-Index via sksurv (matches clinical pipeline)
    c_idx = concordance_index_censored(
        y_surv_test['event'], y_surv_test['time'], df['fused_risk'].values
    )[0]

    # Time-dependent AUC at 5y with IPCW reference from y_surv_ref
    try:
        auc_arr, _ = cumulative_dynamic_auc(
            y_surv_ref, y_surv_test, df['fused_risk'].values, np.array([TARGET_DAYS])
        )
        td_auc = float(auc_arr[0])
    except Exception as e:
        td_auc = np.nan
        print(f"  AUC warning: {e}")

    # IPCW Brier Score at 5y with reference distribution (matches sksurv brier_score in clinical pipeline)
    try:
        _, b_scores = brier_score(
            y_surv_ref, y_surv_test, df['fused_surv_5y'].values, np.array([TARGET_DAYS])
        )
        bs = float(b_scores[0])
    except Exception as e:
        bs = np.nan
        print(f"  Brier warning: {e}")

    return {'c_index': c_idx, 'td_auc': td_auc, 'brier': bs}


def main():
    args = parse_args()
    CLINICAL_DIR = os.path.join(_BASE, args.mode, 'regression')
    output_dir = os.path.join('/nas-ctm01/homes/fmferreira/LUNA/results/late_fusion', args.mode)
    os.makedirs(output_dir, exist_ok=True)

    # Val: 3 folds × ~107 unique patients, zero overlap. Each fold's clinical_risk
    # and imaging_prob_5y come from a DIFFERENT model (trained on different data),
    # so risk scores are not guaranteed comparable across folds. Pooling them into
    # one DataFrame before computing concordance_index_censored mixes cross-fold
    # comparisons between unrelated models' outputs, which corrupts the metric —
    # this previously caused a large discrepancy with the clinical pipeline's own
    # per-fold-then-averaged C-index for the exact same predictions. Fix: score
    # each fold separately, then average — same convention as the clinical pipeline.
    val_dfs = [load_fold(k, 'val', CLINICAL_DIR) for k in range(1, N_FOLDS + 1)]
    val_df_pooled = pd.concat(val_dfs, ignore_index=True)  # only used below as IPCW reference (event/time only, no risk scores — pooling here is safe)

    # Test: same 80 patients across all 3 folds → ensemble by averaging predictions.
    # This IS valid pooling: same patients scored by multiple models, so averaging
    # predictions per patient is standard ensembling — not the same operation as
    # pooling DIFFERENT patients scored by DIFFERENT models.
    test_df = ensemble_test([load_fold(k, 'test', CLINICAL_DIR) for k in range(1, N_FOLDS + 1)])

    print("=" * 65)
    print(f"LATE FUSION — mode: {args.mode}")
    print(f"  Clinical dir: {CLINICAL_DIR}")
    print(f"  Val patients (weight selection): {len(val_df_pooled)} ({N_FOLDS} folds, scored per-fold then averaged)")
    print(f"  Test patients (evaluation):      {len(test_df)}")
    print("=" * 65)

    # IPCW reference: pooling is safe here since this array is (event, time) only —
    # no risk scores involved, so it's just a more stable censoring-distribution
    # estimate (320 patients) than any single fold (~107) would give.
    y_surv_ref = make_surv_array(val_df_pooled)

    # Select best imaging weight: score each fold separately, then average the
    # per-fold metrics (NOT pooled) — consistent with clinical_pipeline_regression.py
    weight_grid = np.linspace(0.0, 1.0, 11)
    best_w, best_val_cindex = 0.5, -np.inf
    sweep_records = []
    for w in weight_grid:
        fold_metrics = [fuse_and_score(vdf, w, y_surv_ref) for vdf in val_dfs]
        avg_m = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
        sweep_records.append({'weight_imaging': round(w, 2), **avg_m})
        if avg_m['c_index'] > best_val_cindex:
            best_val_cindex = avg_m['c_index']
            best_w = w

    print(f"\nVal weight sweep (per-fold metrics averaged across {N_FOLDS} folds):")
    print(pd.DataFrame(sweep_records).to_string(index=False))

    # Evaluate on the ensembled test set with the val-selected weight
    test_m = fuse_and_score(test_df, best_w, y_surv_ref)

    print(f"\nBest weight  : imaging={best_w:.2f} | clinical={1-best_w:.2f}  (val C-idx={best_val_cindex:.4f})")
    print(f"Test C-Index : {test_m['c_index']:.4f}")
    print(f"Test AUC@5y  : {test_m['td_auc']:.4f}")
    print(f"Test Brier   : {test_m['brier']:.4f}")

    result = {'best_weight_imaging': best_w, 'best_weight_clinical': 1 - best_w,
              'val_c_index': best_val_cindex, **{f'test_{k}': v for k, v in test_m.items()}}
    pd.DataFrame([result]).to_csv(
        os.path.join(output_dir, 'LATE_FUSION_WEIGHT_OPTIMIZATION_RANKING.csv'), index=False)
    print(f"\nSaved → {os.path.join(output_dir, 'LATE_FUSION_WEIGHT_OPTIMIZATION_RANKING.csv')}")


if __name__ == "__main__":
    main()
