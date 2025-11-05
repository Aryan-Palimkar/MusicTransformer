import torch
from pathlib import Path
from src.models.transformer import MusicTransformer
from src.data import get_tokenizer
from src.config import TransformerConfig
from src.generation.generator import generate_sequence, tokens_to_midi


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
tokenizer = get_tokenizer()
config = TransformerConfig()
model = MusicTransformer(config, tokenizer).to(device)
checkpoint_path = Path("checkpoints/model.pt")
if checkpoint_path.exists():
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded model from {checkpoint_path}")
else:
    print(f"Warning: No checkpoint found at {checkpoint_path}")

model.eval()
bos_id = tokenizer['BOS_None']
prompt = [bos_id]

generated_tokens = generate_sequence(
    model,
    tokenizer,
    device,
    prompt_tokens=prompt,
    max_new_tokens=2048,
    temperature=1.1,
    top_k=50
)

output_filename = "output.mid"
tokens_to_midi(generated_tokens, tokenizer, output_midi_path=output_filename)
print(f"Generated music saved to {output_filename}")
