import os
import numpy as np
import pandas as pd
import pytorch_lightning as L
import torch
from torchsurv.loss import weibull
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.metrics.auc import Auc

class EncoderDecoderSystem(L.LightningModule):
    def __init__(self, fusion_module, survival_head, learning_rate, tokenizer, config, fold_id):
        super().__init__()
        # 1. Store structural models and hyperparameters
        self.fusion_module = fusion_module
        self.survival_head = survival_head
        self.learning_rate = learning_rate
        self.tokenizer = tokenizer
        self.config = config
        self.fold_id = fold_id

        # 2. Allocate validation monitoring buckets
        self.val_preds = []
        self.val_events = []
        self.val_time = []
        self.val_pids = []
        self.test_preds = []
        self.test_events = []
        self.test_time = []
        self.test_pids = []
        # Flag: set to True externally before calling trainer.validate() after training
        # to trigger saving of the best-checkpoint validation predictions to CSV
        self._save_val_predictions = False
        self.torch_cindex = ConcordanceIndex()
        self.brier_score = BrierScore()
        self.auc = Auc()

        use_lora = getattr(self.config, 'use_lora', False)
        should_freeze = getattr(self.config, 'Freeze_weights', True)

        if use_lora:
            # PEFT already froze base weights and set LoRA adapter weights as trainable.
            # Overriding requires_grad here would break that — just set train mode.
            print("🔧 [SYSTEM INIT] LoRA active — base weights frozen by PEFT, adapters trainable.")
            self.fusion_module.train()
        elif should_freeze:
            print("🔒 [SYSTEM INIT] Freezing Encoders (requires_grad = False)")
            for param in self.fusion_module.parameters():
                param.requires_grad = False
            self.fusion_module.eval()
        else:
            print("🔓 [SYSTEM INIT] Unfreezing Encoders for Active Fine-Tuning!")
            for param in self.fusion_module.parameters():
                param.requires_grad = True

            if not getattr(self.config, 'image', False):
                for param in self.fusion_module.vision_net.parameters():
                    param.requires_grad = False

            if not getattr(self.config, 'text', False) and self.fusion_module.text_net is not None:
                for param in self.fusion_module.text_net.parameters():
                    param.requires_grad = False

            self.fusion_module.train()

        # The attention pooling over a patient's scans must always train,
        # even when the encoders are frozen.
        if getattr(self.fusion_module, 'vision_pool', None) is not None:
            for param in self.fusion_module.vision_pool.parameters():
                param.requires_grad = True

        # Ensure your linear head layers are ALWAYS tracking gradients
        for param in self.survival_head.parameters():
            param.requires_grad = True

        self.grad_clip_val = getattr(config, 'grad_clip_val', 1.0)

        # fup_days is normalized by the dataset's own max follow-up time at load
        # time (see load_data()/load_data_luna() in simple.py), so the 5-year
        # evaluation point and de-normalization back to days must use that same
        # max, not a value hardcoded for a different dataset.
        self.max_fup_days = getattr(config, 'max_fup_days', 2786.0)

    def forward(self, inputs):
        """Pass inputs through the modular pipeline."""
        combined = self.fusion_module(inputs, self.tokenizer)

        log_params = self.survival_head(combined)
        return torch.clamp(log_params, min=-10.0, max=10.0)

    def training_step(self, batch, _batch_idx):
        inputs, event, time = batch
        event, time = event.view(-1).bool(), time.view(-1).float()

        log_params = self(inputs)

        # Weibull NLL is undefined without an event in the batch; drop_last on the
        # train loader makes this practically never fire, but guard just in case.
        if not event.any():
            return None

        loss = weibull.neg_log_likelihood_weibull(log_params, event, time)

        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, event, time = batch
        event, time = event.view(-1).bool(), time.view(-1).float()

        log_params = self(inputs)

        # Always collect predictions — the real metrics (C-index/AUC/Brier) and the
        # epoch val_loss are computed over the full set at epoch end. Only skip the
        # per-batch loss when this batch has no event (Weibull NLL would error).
        loss = None
        if event.any():
            loss = weibull.neg_log_likelihood_weibull(log_params, event, time, reduction='mean')
            self.log("val_loss", loss, prog_bar=True)

        self.val_preds.append(log_params.detach().cpu())
        self.val_events.append(event.detach().cpu())
        self.val_time.append(time.detach().cpu())

        pids = inputs.get('pid', [])
        if isinstance(pids, torch.Tensor):
            self.val_pids.extend(pids.cpu().view(-1).tolist())
        else:
            self.val_pids.extend(list(pids))

        return loss

    def test_step(self, batch, batch_idx):
        inputs, event, time = batch
        event, time = event.view(-1).bool(), time.view(-1).float()

        log_params = self(inputs)

        # As in validation: collect all predictions for epoch-end metrics, and only
        # compute the per-batch loss when the batch contains an event.
        if event.any():
            loss = weibull.neg_log_likelihood_weibull(log_params, event, time, reduction='mean')
            self.log("test_loss", loss, prog_bar=True)

        self.test_preds.append(log_params.detach().cpu())
        self.test_events.append(event.detach().cpu())
        self.test_time.append(time.detach().cpu())

        pids = inputs.get('pid', [])
        if isinstance(pids, torch.Tensor):
            self.test_pids.extend(pids.cpu().view(-1).tolist())
        else:
            self.test_pids.extend(list(pids))


    def on_validation_epoch_end(self):

        preds = torch.cat(self.val_preds, dim=0)
        events = torch.cat(self.val_events, dim=0).bool()
        time = torch.cat(self.val_time, dim=0)

        # scalar new_time → log_hazard returns (n,); 1-D vector → (n, n)
        eval_time_scalar = torch.tensor(1825.0 / self.max_fup_days)

        # C-Index: (n, n) log-hazard matrix (all patients × all times)
        log_hz = weibull.log_hazard(preds, time)
        ts_cindex = self.torch_cindex(log_hz, events, time)

        # Incident AUC at 5y: scalar new_time → (n,) risk scores
        log_hz_t = weibull.log_hazard(preds, new_time=eval_time_scalar)
        final_auc = self.auc(log_hz_t, events, time, new_time=eval_time_scalar).item()

        # IBS: (n, n) survival matrix (all patients × all times)
        surv_all = weibull.survival_function_weibull(preds, time)
        self.brier_score(surv_all, events, time)
        final_brier = self.brier_score.integral().item()

        print(f"[VAL] C-Index: {ts_cindex.item():.4f} | AUC@5y: {final_auc:.4f} | IBS: {final_brier:.4f}")

        self.log_dict({
            'val_cindex': ts_cindex.item(),
            'val_auc': final_auc,
            'val_brier_score': final_brier
        }, prog_bar=True, on_epoch=True)

        if self._save_val_predictions:
            eval_time_scalar = torch.tensor(1825.0 / self.max_fup_days)
            surv_5y = weibull.survival_function_weibull(preds, new_time=eval_time_scalar)
            prob_death_5y = (1.0 - surv_5y).numpy()

            df_val = pd.DataFrame({
                'pid':             np.array(self.val_pids).ravel(),
                'true_event':      events.numpy().astype(int),
                'fup_days':        (time * self.max_fup_days).numpy(),
                'weibull_param_1': preds[:, 0].numpy(),
                'weibull_param_2': preds[:, 1].numpy(),
                'imaging_prob_5y': prob_death_5y,
            })
            save_dir = "/nas-ctm01/homes/fmferreira/LUNA/results/Imaging"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"val_weibull_parameters_fold_{self.fold_id}.csv")
            df_val.to_csv(save_path, index=False)
            print(f"[SAVED VAL] {len(df_val)} predictions → {save_path}")

        # Reset cache buckets to free memory before next epoch begins
        self.val_preds.clear()
        self.val_events.clear()
        self.val_time.clear()
        self.val_pids.clear()
       
    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds, dim=0)
        events = torch.cat(self.test_events, dim=0).bool()
        time = torch.cat(self.test_time, dim=0)

        eval_time_scalar = torch.tensor(1825.0 / self.max_fup_days)

        # C-Index: (n, n) log-hazard matrix
        log_hz = weibull.log_hazard(preds, time)
        ts_cindex = self.torch_cindex(log_hz, events, time)

        # Incident AUC at 5y: scalar new_time → (n,) risk scores
        log_hz_t = weibull.log_hazard(preds, new_time=eval_time_scalar)
        final_auc = self.auc(log_hz_t, events, time, new_time=eval_time_scalar).item()

        # IBS: (n, n) survival matrix
        surv_all = weibull.survival_function_weibull(preds, time)
        self.brier_score(surv_all, events, time)
        final_brier = self.brier_score.integral().item()

        print(f"[TEST] C-Index: {ts_cindex.item():.4f} | AUC@5y: {final_auc:.4f} | IBS: {final_brier:.4f}")

        self.log_dict({
            'test_cindex': ts_cindex.item(),
            'test_auc': final_auc,
            'test_brier_score': final_brier
        }, prog_bar=False, on_epoch=True)

        # Save predictions for late fusion
        surv_5y = weibull.survival_function_weibull(preds, new_time=eval_time_scalar)  # (n,)
        prob_death_5y = (1.0 - surv_5y).numpy()

        df_out = pd.DataFrame({
            'pid':             np.array(self.test_pids).ravel(),
            'true_event':      events.numpy().astype(int),
            'fup_days':        (time * self.max_fup_days).numpy(),   # de-normalize back to days
            'weibull_param_1': preds[:, 0].numpy(),
            'weibull_param_2': preds[:, 1].numpy(),
            'imaging_prob_5y': prob_death_5y,
        })

        save_dir = "/nas-ctm01/homes/fmferreira/LUNA/results/Imaging"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"test_weibull_parameters_fold_{self.fold_id}.csv")
        df_out.to_csv(save_path, index=False)
        print(f"[SAVED] {len(df_out)} predictions → {save_path}")

        self.test_pids.clear()
        self.test_preds.clear()
        self.test_events.clear()
        self.test_time.clear()

    def configure_optimizers(self):
        """Define your parameter tuning parameters right here."""
        param_groups = []
        
        # A. Always track and optimize the primary Survival Head weights
        for param in self.survival_head.parameters():
            param.requires_grad = True
        param_groups.append({'params': self.survival_head.parameters(), 'lr': self.learning_rate})

        # A2. Attention pooling over a patient's scans (always trainable)
        if getattr(self.fusion_module, 'vision_pool', None) is not None:
            param_groups.append({'params': self.fusion_module.vision_pool.parameters(), 'lr': self.learning_rate})

        # B. Grab parameters from your text net prompt learner inside the fusion layer
        if hasattr(self.fusion_module.text_net, 'prompt_learner') and self.fusion_module.text_net.prompt_learner is not None:
            param_groups.append({'params': self.fusion_module.text_net.prompt_learner.parameters(), 'lr': self.learning_rate})

        # C. Handle Fine-tuning or freezing logic for the backbones safely
        use_lora = getattr(self.config, 'use_lora', False)
        if use_lora:
            # Only add the LoRA adapter params (base weights are frozen by PEFT).
            # Exclude the pooling params, already added as their own group above.
            pool_param_ids = set()
            if getattr(self.fusion_module, 'vision_pool', None) is not None:
                pool_param_ids = {id(p) for p in self.fusion_module.vision_pool.parameters()}
            lora_params = [p for p in self.fusion_module.parameters()
                           if p.requires_grad and id(p) not in pool_param_ids]
            if lora_params:
                param_groups.append({
                    'params': lora_params,
                    'lr': self.learning_rate * 0.1,
                })
        elif getattr(self.config, 'image', False) and hasattr(self.fusion_module.vision_net, 'vision_encoder'):
            is_frozen = getattr(self.config, 'Freeze_weights', True)
            for param in self.fusion_module.vision_net.vision_encoder.parameters():
                param.requires_grad = not is_frozen

            if not is_frozen:
                param_groups.append({
                    'params': self.fusion_module.vision_net.vision_encoder.parameters(),
                    'lr': self.learning_rate / 10,
                })

        # Filter out parameters that don't require gradients (frozen weights)
        trainable_param_groups = []
        for group in param_groups:
            trainable_params = [p for p in group['params'] if p.requires_grad]
            if trainable_params:
                trainable_param_groups.append({'params': trainable_params, 'lr': group['lr']})

        optimizer = torch.optim.AdamW(trainable_param_groups, lr=self.learning_rate, weight_decay=1e-5)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7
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