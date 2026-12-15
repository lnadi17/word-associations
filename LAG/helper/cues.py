import json

def generate_dataloader(file, batch_size=1024, max_cues=None):
    with open(file, "r") as f:
        data = json.load(f)
    if max_cues is not None and max_cues > 0:
        data = data[:max_cues]
    start_id = 0
    end_id = min(batch_size, len(data))
    is_end = (len(data) <= start_id)
    while not is_end:
        chunk = data[start_id : end_id].copy()
        start_id += batch_size
        end_id = min(start_id + batch_size, len(data))
        is_end = (len(data) <= start_id)
        yield chunk


