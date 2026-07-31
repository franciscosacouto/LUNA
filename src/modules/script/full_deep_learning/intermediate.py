import torch
import sys
import pandas as pd
import os
from torch.utils.data import DataLoader
import pytorch_lightning as L
import random
import numpy as np
import hydra
import wandb
from lightning.pytorch.loggers import WandbLogger
import copy

project_root = "/nas-ctm01/homes/fmferreira/LUNA"
if project_root not in sys.path:
    sys.path.append(project_root)

from src.modules.architecture.MedImage import MedicalVisionEncoder
from src.modules.architecture.CTClip import ClinicalTextEncoder
from src.modules.architecture.intermediate_fusion import IntermediateFusionModule
from src.modules.architecture.system import EncoderDecoderSystem
from src.modules.architecture.lora_setup import apply_lora

from torchsurv.loss import weibull
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.metrics.auc import Auc

from NLSTPreprocessedKFoldDataLoader import NLSTPreprocessedKFoldDataLoader
from model_setup import get_encoders
from transformers import AutoTokenizer

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


class IntermediateFusionSystem(EncoderDecoderSystem):
    """
    Lightning system for intermediate fusion.

    Identical to EncoderDecoderSystem except for two overrides:

    1. __init__: backbone encoders respect Freeze_weights, but the fusion
       transformer + projections are always trainable — they are freshly
       initialised weights, not pre-trained, so freezing them makes no sense.

    2. configure_optimizers: adds a dedicated param group for the fusion
       components so they are always included in the optimizer regardless of
       the backbone freeze policy.
    """

    def __init__(self, fusion_module, survival_head, learning_rate, tokenizer, config, fold_id):
        # Call grandparent to initialise Lightning state and monitoring buckets,
        # then re-apply the correct freeze logic for intermediate fusion.
        super().__init__(fusion_module, survival_head, learning_rate, tokenizer, config, fold_id)

        # super().__init__ may have frozen all fusion_module params when
        # Freeze_weights=True. Re-enable the fusion-specific parameters
        # (projections, transformer, CLS token) which must always train.
        for param in self.fusion_module.fusion_parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[IF SYSTEM] {trainable:,} trainable parameters after intermediate-fusion override.")

    def configure_optimizers(self):
        param_groups = []

        # A. Survival head — always trainable at base lr
        for param in self.survival_head.parameters():
            param.requires_grad = True
        param_groups.append({'params': list(self.survival_head.parameters()), 'lr': self.learning_rate})

        # B. Fusion transformer + projections + CLS — always trainable at base lr
        fusion_params = [p for p in self.fusion_module.fusion_parameters() if p.requires_grad]
        if fusion_params:
            param_groups.append({'params': fusion_params, 'lr': self.learning_rate})

        # C. Text prompt learner (soft prompts inside ClinicalTextEncoder)
        if (
            self.fusion_module.text_net is not None
            and hasattr(self.fusion_module.text_net, 'prompt_learner')
            and self.fusion_module.text_net.prompt_learner is not None
        ):
            param_groups.append({
                'params': list(self.fusion_module.text_net.prompt_learner.parameters()),
                'lr': self.learning_rate,
            })

        # D. Backbone: LoRA adapters OR unfrozen vision encoder
        use_lora = getattr(self.config, 'use_lora', False)
        if use_lora:
            lora_params = [p for p in self.fusion_module.backbone_parameters() if p.requires_grad]
            if lora_params:
                param_groups.append({'params': lora_params, 'lr': self.learning_rate * 0.1})
        elif getattr(self.config, 'image', False) and hasattr(self.fusion_module.vision_net, 'vision_encoder'):
            is_frozen = getattr(self.config, 'Freeze_weights', True)
            for param in self.fusion_module.vision_net.vision_encoder.parameters():
                param.requires_grad = not is_frozen
            if not is_frozen:
                param_groups.append({
                    'params': list(self.fusion_module.vision_net.vision_encoder.parameters()),
                    'lr': self.learning_rate / 10,
                })

        # Strip empty / fully-frozen groups before handing to AdamW
        trainable_groups = [
            {'params': [p for p in g['params'] if p.requires_grad], 'lr': g['lr']}
            for g in param_groups
            if any(p.requires_grad for p in g['params'])
        ]

        optimizer = torch.optim.AdamW(trainable_groups, lr=self.learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-7
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }


# ---------------------------------------------------------------------------
# Data helpers — identical to simple.py
# ---------------------------------------------------------------------------

def load_data(cancer_path, rootdir, text_path=None, tab_path=None):
    cancer_df = pd.read_csv(cancer_path, usecols=['pid', '5y', 'study_yr', 'reversed', 'sct_slice_final_mapped', 'fup_days'])
    max_time = cancer_df['fup_days'].max()
    cancer_df['fup_days'] = cancer_df['fup_days'] / max_time

    df_paths = search_files(rootdir, pd.DataFrame())
    merged_df = cancer_df.merge(df_paths, on='pid', how='inner')

    if text_path is not None:
        text_df = pd.read_csv(text_path)
        merged_df = merged_df.merge(text_df, how='inner', on='pid')

    if tab_path is not None:
        # Inner join on pid — keeps only patients present in the tabular CSV.
        # The actual feature tensors are served per-sample by the dataloader.
        tab_pids = pd.read_csv(tab_path, usecols=['pid'])
        merged_df = merged_df.merge(tab_pids, on='pid', how='inner')

    return merged_df


def search_files(rootdir, df):
    records = []
    for dirpath, _, filenames in os.walk(rootdir):
        for filename in filenames:
            full_path = os.path.join(dirpath, filename)
            pid = filename.split('_')[0]
            records.append({"pid": int(pid), "file_path": full_path})
    return pd.DataFrame(records).set_index('pid')


def save_results_to_excel(file_path, new_row):
    new_df = pd.DataFrame([new_row])
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_excel(file_path)
            updated_df = pd.concat([existing_df, new_df], ignore_index=True)
            updated_df.to_excel(file_path, index=False)
            print(f"Results successfully appended to {file_path}")
        except Exception as e:
            print(f"Error appending to Excel file: {e}")
            new_df.to_excel(file_path, index=False)
    else:
        new_df.to_excel(file_path, index=False)
        print(f"Created new results file: {file_path}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="/nas-ctm01/homes/fmferreira/LUNA/Configs/", config_name="config_ws_if")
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

    # Fusion hyperparams — add these keys to your config YAML to override defaults
    fusion_dim = getattr(config, 'fusion_dim', 256)
    fusion_n_heads = getattr(config, 'fusion_n_heads', 8)
    fusion_n_layers = getattr(config, 'fusion_n_layers', 2)
    fusion_dropout = getattr(config, 'fusion_dropout', 0.1)

    # Load backbones from disk once
    raw_encoders = get_encoders(config.get('image_encoder'), config.get('text_encoder'), device, config=config)

    # Global tokenizer
    global_tokenizer = None
    if getattr(config, 'text', False):
        global_tokenizer = AutoTokenizer.from_pretrained(
            'microsoft/BiomedVLP-CXR-BERT-specialized',
            do_lower_case=True,
            trust_remote_code=True,
        )

    # Isolated modality encoders
    vision_net = MedicalVisionEncoder(raw_encoders.get('vision'))
    text_net = ClinicalTextEncoder(raw_encoders.get('language')) if raw_encoders.get('language') is not None else None

    # Intermediate fusion module (replaces simple concatenation)
    fusion_module = IntermediateFusionModule(
        vision_net=vision_net,
        text_net=text_net,
        config=config,
        fusion_dim=fusion_dim,
        n_heads=fusion_n_heads,
        n_layers=fusion_n_layers,
        dropout=fusion_dropout,
    )

    BATCH_SIZE = config.BATCH_SIZE_GPU if torch.cuda.is_available() else config.BATCH_SIZE_CPU

    text_path = config.directories.rootdir_text if getattr(config, 'text', False) else None
    tab_path = config.directories.rootdir_tab if getattr(config, 'tabular', False) else None
    lung_metadataframe = load_data(config.directories.cancer_path, config.directories.rootdir, text_path, tab_path)
    lung_metadataframe = lung_metadataframe.rename(columns={'file_path': 'path', '5y': 'label', 'sct_slice_final_mapped': 'sct_slice_num'})
    lung_metadataframe['label'] = lung_metadataframe['label'].astype(int)

    data_loader_manager = NLSTPreprocessedKFoldDataLoader(config=config, lung_metadataframe=lung_metadataframe)
    dataloaders = data_loader_manager.get_dataloaders()
    all_fold_results = []
    num_folds = len(dataloaders['train'])

    train_labels = dataloaders['train'][0].dataset.labels
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor([n_neg / (n_pos + 1e-8)], dtype=torch.float32)

    # Sample forward pass: materialises LazyLinear projections and confirms output dim
    batch_sample = next(iter(dataloaders['train'][0]))
    inputs_sample = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_sample[0].items()}

    with torch.no_grad():
        fusion_module.eval()
        sample_output = fusion_module(inputs_sample, global_tokenizer)
        total_input_features = sample_output.shape[-1]  # == fusion_dim after projection

    print(f"Intermediate Fusion Output Dimension: {total_input_features}  (fusion_dim={fusion_dim})")

    # --- CROSS VALIDATION LOOP ---
    for fold_id in range(num_folds):
        print(f"\n====================== STARTING FOLD {fold_id + 1}/{num_folds} ======================")

        dataloader_train = dataloaders['train'][fold_id]
        dataloader_val = dataloaders['validation'][fold_id]
        dataloader_test = dataloaders['test'][fold_id]

        out_features = 1 if config.Binary_model else 2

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
            check_on_train_epoch_end=False,
        )

        model_str = f"best_{config.model_name}_if"
        checkpoint_callback = L.callbacks.ModelCheckpoint(
            monitor='val_loss',
            dirpath=f'checkpoints_if/fold_{fold_id:02d}',
            filename=model_str + '-{epoch:02d}-{val_loss:.2f}',
            save_top_k=1,
            mode='min',
        )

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

        lightning_model = IntermediateFusionSystem(
            fusion_module=fold_fusion,
            survival_head=head_architecture,
            learning_rate=LEARNING_RATE,
            tokenizer=global_tokenizer,
            config=config,
            fold_id=fold_id + 1,
        )

        current_wandb_logger = WandbLogger(
            project=config.project,
            name=f"{config.model_name}_IF_Fold_{fold_id + 1}",
            config={
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "model_type": "IntermediateFusion_Weibull_Survival",
                "fusion_dim": fusion_dim,
                "fusion_n_heads": fusion_n_heads,
                "fusion_n_layers": fusion_n_layers,
            },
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

        current_trainer.fit(lightning_model, dataloader_train, dataloader_val)

        test_results_list = current_trainer.test(lightning_model, dataloaders=dataloader_test, ckpt_path='best', verbose=True)
        test_results_fold = test_results_list[0]

        lightning_model._save_val_predictions = True
        current_trainer.validate(lightning_model, dataloaders=dataloader_val, ckpt_path='best', verbose=False)
        lightning_model._save_val_predictions = False

        all_fold_results.append(test_results_fold)
        wandb.finish()

    # --- END CV LOOP ---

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
        "Model_Name": config.model_name + "_IntermediateFusion",
        "Learning_Rate": LEARNING_RATE,
        "Fusion_Dim": fusion_dim,
        "Fusion_Heads": fusion_n_heads,
        "Fusion_Layers": fusion_n_layers,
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
