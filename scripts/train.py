import torch
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from src.data.dataset import MidiDataset
from src.data import get_tokenizer
from src.models.transformer import MusicTransformer
from src.training.trainer import Trainer
from src.config import TransformerConfig
from src.training.scheduler import get_lr_schedule_with_warmup


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
config = TransformerConfig()
tokenizer = get_tokenizer()
TOKEN_DIR = Path("data/tokens")
dataset = MidiDataset(TOKEN_DIR, config.block_size, tokenizer, stride=config.block_size, augment=True)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, test_size])
batch_size = 8
dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
test_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

model = MusicTransformer(config, tokenizer).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.98), weight_decay=0.01, fused=True)

epochs = 200
total_steps = len(dataloader) * epochs
warmup_steps = total_steps // 20
scheduler = get_lr_schedule_with_warmup(optimizer, warmup_steps, total_steps)

trainer = Trainer(model, dataloader, optimizer, scheduler, device, epochs)

print("Starting training...")
trainer.train()
print("\nEvaluating on validation set...")
trainer.evaluate(test_dataloader)
