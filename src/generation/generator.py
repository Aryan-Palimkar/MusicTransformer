import torch
from tqdm import tqdm
from pathlib import Path

def generate_sequence(model, tokenizer, device, prompt_tokens, max_new_tokens, temperature=1.15, top_k=35):
    model.eval()
    idx = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    
    eos_id = tokenizer['EOS_None']
    
    for _ in tqdm(range(max_new_tokens), desc="Generating"):
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]
        
        with torch.no_grad():
            logits, _ = model(idx_cond)
        
        logits = logits[:, -1, :] / temperature
        
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = torch.nn.functional.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        
        if idx_next.item() == eos_id:
            break
            
        idx = torch.cat((idx, idx_next), dim=1)
        
    return idx[0].tolist()


def tokens_to_midi(tokens, tokenizer, output_midi_path="output.mid"):
    score_object = tokenizer.decode([tokens])
    output_path = Path(output_midi_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    score_object.dump_midi(str(output_path))