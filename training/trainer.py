import torch
from training.evaluator import Evaluator
from losses.total_loss import CIEGDTLoss

class Trainer:
    def __init__(self, config, model, dataloader_bundle, optimizer, scheduler):
        self.config = config
        self.model = model
        self.train_loader = dataloader_bundle['train_loader']
        self.label_cols = dataloader_bundle['label_cols']
        self.tokenizer = dataloader_bundle['tokenizer']
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = config.get('device', 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=config['training'].get('use_amp', True))
        
        from training.trainer_utils import compute_pos_weight
        pos_weight = compute_pos_weight(dataloader_bundle['train_df'], self.label_cols)
        self.criterion = CIEGDTLoss(config, pos_weight)
        self.evaluator = Evaluator(config, model, self.label_cols, self.device)

    def train_epoch(self, epoch, max_batches=None):
        self.model.train()
        total_loss = 0
        loss_details = {}
        
        valid_keys = ['input_ids', 'attention_mask', 'token_type_ids']

        for batch_idx, batch in enumerate(self.train_loader):
            if max_batches and batch_idx >= max_batches:
                break
            self.optimizer.zero_grad()
            
            model_inputs = {k: v.to(self.device) for k, v in batch.items() if k in valid_keys}
            batch_to_device = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            with torch.amp.autocast('cuda', enabled=self.config['training'].get('use_amp', True)):
                outputs = self.model(**model_inputs, return_interpretability=True)
                loss, details = self.criterion(self.model, batch_to_device, outputs, self.tokenizer)

            self.scaler.scale(loss).backward()
            if self.config['training'].get('grad_clip'):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['grad_clip'])
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            for k, v in details.items():
                loss_details[k] = loss_details.get(k, 0) + v

        avg_loss = total_loss / len(self.train_loader)
        avg_details = {k: v / len(self.train_loader) for k, v in loss_details.items()}
        return avg_loss, avg_details

    def evaluate(self, loader, max_batches=None):
        return self.evaluator.evaluate(loader, max_batches=max_batches)
