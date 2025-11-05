import os
from dataclasses import dataclass

@dataclass
class TransformerConfig:
    block_size: int = 2048
    vocab_size: int = 478
    n_layers: int = 6
    n_heads: int = 8
    n_embed: int = 512

class Config:
    def __init__(self):
        # Model hyperparameters
        self.block_size = 2048
        self.vocab_size = 478
        self.n_layers = 6
        self.n_heads = 8
        self.n_embed = 512
        
        # Training parameters
        self.batch_size = 8
        self.effective_batch_size = 64
        self.accum_steps = self.effective_batch_size // self.batch_size
        self.epochs = 200
        self.learning_rate = 1e-4
        self.weight_decay = 0.01
        
        # Paths
        self.midi_dir = os.path.join("data", "maestro-v3.0.0")
        self.token_dir = os.path.join("data", "tokens")
        self.checkpoint_dir = "checkpoints"
        self.output_dir = "outputs"
        
        # Tokenizer configuration
        self.tokenizer_config = {
            "num_velocities": 32,
            "use_programs": False,
            "use_time_signatures": False,
            "use_chords": False,
            "use_sustain_pedals": True,
        }