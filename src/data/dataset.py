from torch.utils.data import Dataset
import torch
import numpy as np
from pathlib import Path

class MidiDataset(Dataset):
    def __init__(self, tokens_dir: Path, block_size: int, tokenizer, stride=None, augment=True):
        self.block_size = block_size
        self.stride = stride if stride is not None else block_size
        self.tokenizer = tokenizer
        self.augment = augment

        # special tokens
        self.pad_id = tokenizer.special_tokens_ids[0]  # PAD_None
        self.bos_id = tokenizer.special_tokens_ids[1]  # BOS_None
        self.eos_id = tokenizer.special_tokens_ids[2]  # EOS_None
        self.mask_id = tokenizer.special_tokens_ids[3]

        self.samples = []

        for path in tokens_dir.glob("**/*.json"):
            list_of_tracks = tokenizer.load_tokens(path)
            for ids in list_of_tracks:
                ids = [self.bos_id] + list(ids) + [self.eos_id]

                for i in range(0, len(ids), self.stride):
                    chunk = ids[i : i + block_size + 1]
                    if len(chunk) < block_size + 1:
                        pad_chunk = torch.full((block_size + 1,), self.pad_id, dtype=torch.long)
                        pad_chunk[: len(chunk)] = torch.tensor(chunk, dtype=torch.long)
                        chunk = pad_chunk
                    else:
                        chunk = torch.tensor(chunk, dtype=torch.long)
                    self.samples.append(chunk)

        print(f"Loaded {len(self.samples)} chunks (stride={self.stride}) from {tokens_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chunk = self.samples[idx]

        if self.augment:
            chunk = self.apply_augmentation(chunk.clone())

        return chunk[:-1], chunk[1:]

    def apply_augmentation(self, chunk: torch.Tensor) -> torch.Tensor:
        tokens = [self.tokenizer[t] for t in chunk.tolist()]

        if np.random.rand() < 0.5:
            transpose = np.random.randint(-6, 7)
            tokens = self.transpose(tokens, transpose)

        if np.random.rand() < 0.3:
            jitter = np.random.randint(-2, 3)
            tokens = self.jitter_velocity(tokens, jitter)

        if np.random.rand() < 0.3:
            tokens = self.jitter_timing(tokens)

        return torch.tensor([self.tokenizer.vocab.get(t, self.tokenizer.special_tokens_ids[0]) for t in tokens], dtype=torch.long)

    def transpose(self, tokens, semitones):
        new_tokens = []
        for t in tokens:
            if t.startswith("Note-On") or t.startswith("Note-Off"):
                note_type, pitch = t.split("_")
                pitch = int(pitch)
                pitch = max(0, min(127, pitch + semitones))
                new_tokens.append(f"{note_type}_{pitch}")
            else:
                new_tokens.append(t)
        return new_tokens

    def jitter_velocity(self, tokens, jitter):
        new_tokens = []
        nb_velocities = self.tokenizer.config.num_velocities
        for t in tokens:
            if t.startswith("Velocity"):
                _, vel = t.split("_")
                vel = int(vel)
                vel = max(0, min(nb_velocities-1, vel + jitter))
                new_tokens.append(f"Velocity_{vel}")
            else:
                new_tokens.append(t)
        return new_tokens

    def jitter_timing(self, tokens):
        new_tokens = []
        for t in tokens:
            if t.startswith("Time-Shift"):
                _, shift = t.split("_")
                shift = int(shift)
                shift = max(1, shift + np.random.choice([-1, 0, 1]))
                new_tokens.append(f"Time-Shift_{shift}")
            else:
                new_tokens.append(t)
        return new_tokens
