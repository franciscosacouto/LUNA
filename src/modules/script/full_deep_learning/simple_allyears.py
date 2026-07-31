import torch
import sys
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import pytorch_lightning as L
import random
import numpy as np
import hydra
from omegaconf import open_dict
import wandb
from collections import defaultdict
from lightning.pytorch.loggers import WandbLogger
import copy


project_root = "/nas-ctm01/homes/fmferreira/LUNA"
if project_root not in sys.path:
    sys.path.append(project_root)

# 1. IMPORT YOUR BRAND NEW CLEAN MODULAR FILES
from src.modules.architecture.MedImage import MedicalVisionEncoder
from src.modules.architecture.CTClip import ClinicalTextEncoder
from src.modules.architecture.fusion import MultiModalFusionModule
from src.modules.architecture.system import EncoderDecoderSystem
from src.modules.architecture.lora_setup import apply_lora

from NLSTPreprocessedKFoldDataLoader import NLSTPreprocessedKFoldDataLoader
from model_setup import get_encoders
from transformers import AutoTokenizer

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def load_data_luna_allyears(labels_path, splits_path, rootdir):
    """LUNA25 all-years survival, one sample per scan (no cross-year bagging).

    Unlike load_data_luna() in simple.py, which bags every screening year of a
    patient into one MIL bag, this keeps every '<pid>_<year>' row as its own
    independent training example -- each year already has its own landmark
    outcome/follow-up time in labels_path (finaldeathlc/fup_days_new computed
    forward from that year), so no label broadcasting is needed.

    Patient-safety of the split: luna_outcomes_splits.csv's split_fold_* columns
    are already patient-grouped -- every year-row of a given true patient carries
    the same split value (verified: 0/333 patients have inconsistent folds) -- so
    a plain row-level join here cannot leak a patient across train/val/test.

    Synthetic per-scan id: NLSTPreprocessedDataLoader groups rows into a "bag" by
    the 'pid' column. To stop it from re-bagging a patient's years together (which
    is exactly what load_data_luna wants but this script doesn't), each row gets
    its own id = true_pid * 10 + year (years are single-digit 0-2, asserted
    below) instead of the shared true patient id. Decode with divmod(pid, 10).
    NOTE: this synthetic id is scan-level, not the true patient id, so it is NOT
    compatible with the tabular branch (_get_tabular_data looks up features_df by
    true pid) -- fine while tabular/text stay False as in the existing configs.
    """
    labels_df = pd.read_csv(labels_path)  # <pid>_<year>, finaldeathlc, fup_days_new (one row per scan-year)
    splits_df = pd.read_csv(splits_path)  # <pid>_<year>, split_fold_1, split_fold_2, split_fold_3

    labels_df = labels_df.rename(columns={'pid': 'path', 'finaldeathlc': 'label', 'fup_days_new': 'fup_days'})
    labels_df = labels_df[['path', 'label', 'fup_days']]
    labels_df['label'] = labels_df['label'].astype(int)

    splits_df = splits_df.rename(columns={'pid': 'path'})

    # Row-level join: every scan-year keeps its own label/time, nothing broadcast
    merged_df = splits_df.merge(labels_df, on='path', how='inner')

    true_pid = merged_df['path'].astype(str).str.split('_').str[0].astype(int)
    year = merged_df['path'].astype(str).str.split('_').str[1].astype(int)
    assert year.max() < 10, "synthetic id encoding (true_pid * 10 + year) assumes single-digit years"
    merged_df['pid'] = true_pid * 10 + year

    # A few split rows have no preprocessed image on disk; drop them (and any dup path)
    merged_df = merged_df.drop_duplicates(subset='path')
    exists = merged_df['path'].apply(lambda p: os.path.exists(os.path.join(rootdir, f"{p}.npy")))
    merged_df = merged_df[exists].reset_index(drop=True)

    max_time = merged_df['fup_days'].max()
    merged_df['fup_days'] = merged_df['fup_days'] / max_time
    return merged_df, max_time


def save_results_to_excel(file_path, new_row):
    new_df = pd.DataFrame([new_row])
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_excel(file_path)
            updated_df = pd.concat([existing_df, new_df], ignore_index=True)
            updated_df.to_excel(file_path, index=False)
            print(f"✅ Results successfully appended to {file_path}")
        except Exception as e:
            print(f"⚠️ Error appending to Excel file: {e}")
            new_df.to_excel(file_path, index=False)
    else:
        new_df.to_excel(file_path, index=False)
        print(f"✅ Created new results file: {file_path}")


@hydra.main(version_base=None, config_path="/nas-ctm01/homes/fmferreira/LUNA/Configs/", config_name="config_img_ws_allyears")
def main(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    EPOCHS = config.EPOCHS
    LEARNING_RATE = config.LEARNING_RATE
    SEED = config.SEED

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError:
        torch.use_deterministic_algorithms(False)

    # 2. LOAD BACKBONES FROM DISK ONCE
    raw_encoders = get_encoders(config.get('image_encoder'), config.get('text_encoder'), device, config=config)

    # 3. INITIALIZE GLOBAL TOKENIZER
    global_tokenizer = None
    if getattr(config, 'text', False):
        global_tokenizer = AutoTokenizer.from_pretrained(
            'microsoft/BiomedVLP-CXR-BERT-specialized',
            do_lower_case=True,
            trust_remote_code=True
        )

    # 4. INSTANTIATE YOUR ISOLATED FEATURE ENCODERS NATIVELY
    # No more complex MODULE_MAP lookup dictionary needed!
    # vision_net is only built when an image encoder is actually configured --
    # MedicalVisionEncoder(None) raises, and LUNA has no image modality yet.
    vision_net = MedicalVisionEncoder(raw_encoders.get('vision')) if raw_encoders.get('vision') is not None else None
    text_net = ClinicalTextEncoder(raw_encoders.get('language')) if raw_encoders.get('language') is not None else None

    # Assemble your unified multi-modal fusion wrapper
    fusion_module = MultiModalFusionModule(vision_net=vision_net, text_net=text_net, config=config)
    # Pooling owns params (LazyLinear); keep the whole module on-device for the
    # sample forward below that materialises them before the per-fold deepcopy.
    fusion_module = fusion_module.to(device)

    # Setup batch limits
    BATCH_SIZE = config.BATCH_SIZE_GPU if torch.cuda.is_available() else config.BATCH_SIZE_CPU

    # This script only supports the LUNA all-years, per-scan pipeline (every
    # screening year is its own sample); config.dataset_name must still be
    # 'LUNA' so the shared NLSTPreprocessedDataLoader picks the LUNA slice-
    # loading codepath.
    lung_metadataframe, max_fup_days = load_data_luna_allyears(
        config.directories.labels_path, config.directories.splits_path, config.directories.rootdir
    )

    # eval_time_scalar / fup_days de-normalization in EncoderDecoderSystem must use
    # the same max follow-up time that 'fup_days' was normalized by above.
    with open_dict(config):
        config.max_fup_days = float(max_fup_days)

    data_loader_manager = NLSTPreprocessedKFoldDataLoader(config=config, lung_metadataframe=lung_metadataframe)
    dataloaders = data_loader_manager.get_dataloaders()
    all_fold_results = []
    num_folds = len(dataloaders['train'])

    # Calculate pos_weights for survival head configurations
    train_labels = dataloaders['train'][0].dataset.labels
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor([n_neg / (n_pos + 1e-8)], dtype=torch.float32)

    # Calculate dynamic input sizing for the fully connected survival head layers
    batch_sample = next(iter(dataloaders['train'][0]))
    inputs_sample = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_sample[0].items()}

    with torch.no_grad():
        fusion_module.eval()
        sample_output = fusion_module(inputs_sample, global_tokenizer)
        total_input_features = sample_output.shape[-1]

    print(f"✅ Dynamic Multimodal Combined Feature Input Dimension: {total_input_features}")

    # --- CROSS VALIDATION LOOP ---
    for fold_id in range(num_folds):
        print(f"\n====================== STARTING FOLD {fold_id + 1}/{num_folds} ======================")

        dataloader_train = dataloaders['train'][fold_id]
        dataloader_val = dataloaders['validation'][fold_id]
        dataloader_test = dataloaders['test'][fold_id]

        # Continuous models output 2 parameters (Weibull scale + shape), binary outputs 1
        out_features = 1 if config.Binary_model else 2

        # Build your survival head layers natively
        head_architecture = torch.nn.Sequential(
            torch.nn.BatchNorm1d(total_input_features),
            torch.nn.Linear(total_input_features, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(128, out_features),
        )

        early_stop_callback = L.callbacks.EarlyStopping(
            monitor=config.early_stopping.monitor,
            patience=config.early_stopping.patience,
            verbose=config.early_stopping.verbose,
            mode=config.early_stopping.mode,
            check_on_train_epoch_end=False
        )

        model_str = f"best_{config.model_name}"
        checkpoint_callback = L.callbacks.ModelCheckpoint(
            monitor='val_loss',
            dirpath=f'checkpoints/fold_{fold_id:02d}',
            filename=model_str + '-{epoch:02d}-{val_loss:.2f}',
            save_top_k=1,
            mode='min',
        )

        # 5. INITIALIZE YOUR RESTURCTURED PYTORCH LIGHTNING SYSTEM FILE
        fold_fusion = copy.deepcopy(fusion_module)
        if getattr(config, 'use_lora', False):
            lora_cfg = config.lora
            fold_fusion.vision_net.vision_encoder = apply_lora(
                fold_fusion.vision_net.vision_encoder,
                r=lora_cfg.r,
                alpha=lora_cfg.alpha,
                dropout=lora_cfg.dropout,
                target_modules=list(lora_cfg.target_modules),
            )

        lightning_model = EncoderDecoderSystem(
            fusion_module=fold_fusion,
            survival_head=head_architecture,
            learning_rate=LEARNING_RATE,
            tokenizer=global_tokenizer,
            config=config,
            fold_id=fold_id + 1
        )

        trainable = sum(p.numel() for p in lightning_model.parameters() if p.requires_grad)
        print(f"The model has {trainable:,} trainable parameters.")

        current_wandb_logger = WandbLogger(
            project=config.project,
            name=f"{config.model_name}_Fold_{fold_id+1}",
            config={"learning_rate": LEARNING_RATE, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "model_type": "Modular_Weibull_Survival"},
        )

        current_trainer = L.Trainer(
            max_epochs=EPOCHS,
            accelerator="auto",
            devices=1,
            deterministic=False,
            logger=current_wandb_logger,
            callbacks=[early_stop_callback, checkpoint_callback],
            log_every_n_steps=10,
            gradient_clip_val=getattr(config, 'grad_clip_val', 1.0),
        )

        # Train and validate model setup parameters via system configurations
        current_trainer.fit(lightning_model, dataloader_train, dataloader_val)

        # Run test set using the top checkpoint tracked across training
        test_results_list = current_trainer.test(lightning_model, dataloaders=dataloader_test, ckpt_path='best', verbose=True)
        test_results_fold = test_results_list[0]

        # Save validation predictions from the best checkpoint for late fusion weight selection
        lightning_model._save_val_predictions = True
        current_trainer.validate(lightning_model, dataloaders=dataloader_val, ckpt_path='best', verbose=False)
        lightning_model._save_val_predictions = False

        all_fold_results.append(test_results_fold)
        wandb.finish()

    # --- END CV LOOP ---

    # Gather global results across cross-validation blocks using torchsurv metrics
    avg_loss = np.mean([r.get('test_loss', 0) for r in all_fold_results])
    std_loss = np.std([r.get('test_loss', 0) for r in all_fold_results])
    avg_cindex = np.mean([r.get('test_cindex', 0) for r in all_fold_results])
    std_cindex = np.std([r.get('test_cindex', 0) for r in all_fold_results])
    avg_auc = np.mean([r.get('test_auc', 0) for r in all_fold_results])
    std_auc = np.std([r.get('test_auc', 0) for r in all_fold_results])
    avg_brier = np.mean([r.get('test_brier_score', 0) for r in all_fold_results])
    std_brier = np.std([r.get('test_brier_score', 0) for r in all_fold_results])

    print(f"\n====================== CV COMPLETE ({num_folds} Folds) ======================")
    print(f"Average Test C-Index     : {avg_cindex:.4f} ± {std_cindex:.4f}")
    print(f"Average Test 5Y AUC      : {avg_auc:.4f} ± {std_auc:.4f}")
    print(f"Average Test Brier Score : {avg_brier:.4f} ± {std_brier:.4f}")

    final_summary = {
        "Model_Name": config.model_name,
        "Learning_Rate": LEARNING_RATE,
        "Total_Folds": num_folds,
        "Avg_Test_Loss": avg_loss,
        "Std_Test_Loss": std_loss,
        "Avg_Test_CIndex": avg_cindex,
        "Std_Test_CIndex": std_cindex,
        "Avg_Test_AUC_5Y": avg_auc,
        "Std_Test_AUC_5Y": std_auc,
        "Avg_Test_Brier_Score": avg_brier,
        "Std_Test_Brier_Score": std_brier,
        "Seed": config.SEED,
    }

    save_results_to_excel("Experiments_Summary_v2.xlsx", final_summary)

if __name__ == "__main__":
    main()
