import os
import random

src_dir = "data/raw/LibriSpeech/test-clean"
base_output = "data/raw/LibriSpeech"

speakers = sorted([
    d for d in os.listdir(src_dir)
    if os.path.isdir(os.path.join(src_dir, d))
])

random.seed(42)
random.shuffle(speakers)

train_speakers = speakers[:32]
val_speakers = speakers[32:36]
test_speakers = speakers[36:]

splits = {
    "train": train_speakers,
    "val": val_speakers,
    "test": test_speakers
}

for split_name, spk_list in splits.items():
    split_path = os.path.join(base_output, split_name)
    os.makedirs(split_path, exist_ok=True)
    for spk in spk_list:
        src = os.path.join(src_dir, spk)
        dst = os.path.join(split_path, spk)

print(f"Done! Speakers -> Train:{len(train_speakers)} | Val: {len(val_speakers)} | Test: {len(test_speakers)}")