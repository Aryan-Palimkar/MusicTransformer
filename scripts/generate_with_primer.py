from pathlib import Path
import torch
from src.data import get_tokenizer
from src.models.transformer import MusicTransformer
from src.config import TransformerConfig
from src.generation.generator import generate_sequence, tokens_to_midi




seed_midi_path = "./primer.mid"
num_prompt_tokens = 256

try:
    tokenizer = get_tokenizer()
    token_tracks = tokenizer.decode(seed_midi_path)
    seed_tok_sequence = token_tracks[0]
    seed_tokens_from_file = list(seed_tok_sequence)[:num_prompt_tokens]
    bos_id = tokenizer['BOS_None']
    prompt_tokens = [bos_id] + seed_tokens_from_file
    print(f"Using {len(prompt_tokens)} tokens as a prompt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TransformerConfig()
    model = MusicTransformer(config, tokenizer).to(device)
    
    checkpoint_path = Path("checkpoints/model.pt")
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded model from {checkpoint_path}")
    else:
        print(f"Warning: No checkpoint found at {checkpoint_path}")
    
    model.eval()
    generated_tokens = generate_sequence(
        model,
        tokenizer,
        device,
        prompt_tokens=prompt_tokens,
        max_new_tokens=2048,
        temperature=1.1,
        top_k=30
    )
    output_filename = "outputs/output.mid"
    tokens_to_midi(generated_tokens, tokenizer, output_midi_path=output_filename)
    print(f"Successfully generated music from seed and saved to {output_filename}")
except FileNotFoundError:
    print(f"Error: Seed file not found at {seed_midi_path}")
except Exception as e:
    print(f"An error occurred: {e}")
