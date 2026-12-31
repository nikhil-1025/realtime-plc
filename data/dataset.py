import os
import glob
import torch
import torchaudio
import numpy as np
import random
from torch.utils.data import Dataset


def generate_gilbert_elliot_mask(num_frames: int,
                                p_good_to_bad: float=0.04,
                                p_bad_to_good: float=0.25,
                                loss_in_bad: float=0.90) -> np.ndarray:
    mask = np.ones(num_frames, dtype=np.float32) # initialize all frames are recieved(1.0 = recieved, 0.0=lost)
    in_bad_state = False # start the simulated connection in healthy "good" state

    for i in range(num_frames):
        if(in_bad_state): # check network currently experiencing congestion/burst loss
            if(random.random() < loss_in_bad): # drop current 10ms packet with 90% probability
                mask[i] = 0.0
            if(random.random() < p_bad_to_good): # checks network congestion clears up for the next frame
                in_bad_state = False
        else:
            if(random.random() < p_good_to_bad): # checks if a sudden network burst starts at frame 'i'
                in_bad_state = True
                if(random.random() < loss_in_bad):
                    mask[i] = 0.0

    # safety check: if random crolls produce 0% packet loss, force at least one 10ms packet drop
    if(np.all(mask == 1.0) and (num_frames > 4)):
        drop_index = random.randint(2, num_frames-2) # avoiding dropping od edges
        mask[drop_index] = 0.0

    return mask


class PLCDataset:
    def __init__(self, data_dir:str,
                 sample_rate: int = 16000,
                 chunk_seconds: float = 2.0,
                 frame_ms: int = 10,
                 p_good_to_bad: float = 0.04,
                 p_bad_to_good: float = 0.25,
                 is_train: bool = True): # True = random crop per epoch, False = deterministic crop for evaluation
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_seconds)
        self.frame_samples = int(sample_rate * (frame_ms/1000.0))
        self.num_frames = self.chunk_samples // self.frame_samples

        # verify clip length divides evenly into 160-packet samples with zero remainder
        assert self.chunk_samples % self.frame_samples == 0, (
            "chunk_samples must be an exact multiple of 160(10ms at 16kHz)"
        )

        self.p_bad_to_good = p_bad_to_good
        self.p_good_to_bad = p_good_to_bad
        self.is_train = is_train

        # recurseively find all .flac & .wav files inside the data_dir and sort the, deterministically
        self.file_paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.flac"), recursive=True) 
                                 + glob.glob(os.path.join(data_dir, "**", "*.wav"), recursive=True))

        # if dataset folder is empty or wrong, raise an error
        if(len(self.file_paths) == 0):
            raise RuntimeError(f"No .flac or .wav files found in '{data_dir}'")

    def __len__(self) -> int:
        return len(self.file_paths)

    def _load_and_standardize(self, path:str) -> torch.Tensor:
        waveform, sr = torchaudio.load(path)

        # mono channel
        if(waveform.shape[0] > 1):
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # resample to 16000
        if(sr != 16000):
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # making no. of samples of waveform = chunk_samples
        if(waveform.shape[1] < self.chunk_samples):
            padding = self.chunk_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        elif(waveform.shape[1] > self.chunk_samples):
            start = random.randint(0, waveform.shape[1] - self.chunk_samples)
            waveform= waveform[:, start:start+self.chunk_samples]

        peak = torch.max(torch.abs(waveform)) # highest amplitude of the waveform
        if(peak > 0): # avoid dividing by zero on completely silent files
            waveform = (waveform/peak)*0.9 # normalize peak amplitude to 0.9 so signal stay safely inside [-1, 1]

        return waveform

    def __getitem__(self, index:int):
        clean_wave = self._load_and_standardize(self.file_paths[index])

        # generate a fresh 200-frame binary packet loss mask
        frame_mask = generate_gilbert_elliot_mask(num_frames=self.num_frames,
                                                  p_good_to_bad=self.p_good_to_bad,
                                                  p_bad_to_good=self.p_bad_to_good
                                                  )

        # Sample-and-Hold: carry last received 10ms packet forward during drops (no dead zeros!)
        held_wave = clean_wave.clone()
        last_good = torch.zeros(1, self.frame_samples)
        for i in range(self.num_frames):
            start = i * self.frame_samples
            end = start + self.frame_samples
            if(frame_mask[i] > 0.5):
                last_good = clean_wave[:, start:end].clone()
            else:
                held_wave[:, start:end] = last_good # feed last valid pith instead of 0.0

        
        return held_wave, clean_wave, torch.from_numpy(frame_mask)


if(__name__ == '__main__'):
    sample_dir = 'data/raw/LibriSpeech/test-clean'
    if(os.path.exists(sample_dir)):
        ds = PLCDataset(sample_dir, is_train=False)
        degraded, clean, mask = ds[0]

        loss_percentage = (1.0 - mask.mean().item())*100
        max_burst_frames = 0
        current_burst = 0

        for i in mask.tolist():
            if(i==0.0):
                current_burst +=1
                max_burst_frames = max(max_burst_frames, current_burst)
            else:
                current_burst = 0

        print(f"Loaded utterances: {len(ds)}")
        print(f"Tensor shapes -> Degraded:{degraded.shape} | Clean:{clean.shape} | Mask:{mask.shape}")
        print(f"Total Packet Loss: {loss_percentage:.1f}% | Long Burst gap: {max_burst_frames}")

        os.makedirs("checkpoints", exist_ok=True)
        torchaudio.save("checkpoints/sample_clean.wav", clean, 16000)
        torchaudio.save("checkpoints/sample_degraded_10ms.wav", degraded, 16000)
        print("Saved checkpoints/sample_clean.wav and checkpoints/sample_degraded_10ms.wav")
    else:
        print(f"Directory '{sample_dir}' not found. Download LibriSpeech test-clean first.")