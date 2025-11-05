from miditok import REMI

_tokenizer = None

def get_tokenizer():
    """Initialize and return the MIDI tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        tokenizer_config = {
            "num_velocities": 32,
            "use_programs": False,
            "use_time_signatures": False,
            "use_chords": False,
            "use_sustain_pedals": True,
        }
        _tokenizer = REMI(params=tokenizer_config)
    return _tokenizer