def map_text_to_class(text):
    text = text.lower()

    if any(w in text for w in ["drum", "kick", "snare", "beat", "percussion"]):
        return "drums"
    if any(w in text for w in ["key", "piano", "synth", "melody", "chord"]):
        return "keys"

    return None
