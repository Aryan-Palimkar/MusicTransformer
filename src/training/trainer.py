from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
from pathlib import Path

class Trainer:
    def __init__(self, model, dataloader, optimizer, scheduler, device, epochs, checkpoint_dir="checkpoints"):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.epochs = epochs
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_loss = float('inf')

    def train(self):
        for epoch in range(self.epochs):
            total_loss = 0
            self.model.train()
            progress_bar = tqdm(self.dataloader, desc=f"Epoch {epoch + 1}/{self.epochs}", leave=False)

            for i, (input_ids, labels) in enumerate(progress_bar):
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()
                _, loss = self.model(input_ids, targets=labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()

                total_loss += loss.item()
                progress_bar.set_postfix(loss=loss.item(), lr=self.scheduler.get_last_lr()[0])

            avg_loss = total_loss / len(self.dataloader)
            print(f"Epoch {epoch + 1} | Average Loss: {avg_loss:.4f}")
            
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint(epoch, avg_loss, is_best=True)
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, avg_loss, is_best=False)

    def evaluate(self, val_dataloader):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for input_ids, labels in val_dataloader:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                logits, loss = self.model(input_ids, targets=labels)
                total_loss += loss.item()

        avg_val_loss = total_loss / len(val_dataloader)
        print(f"Validation Loss: {avg_val_loss:.4f}")
        return avg_val_loss
    
    def save_checkpoint(self, epoch, loss, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
        }
        
        if is_best:
            checkpoint_path = self.checkpoint_dir / "model.pt"
            torch.save(self.model.state_dict(), checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")
        else:
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")