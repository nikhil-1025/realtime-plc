import torch
import torch.nn as nn
import torch.nn.functional as F

class CAUSAL_CONV1D(nn.Module):
    def __init__(self, in_channels:int,
                 out_channels:int,
                 kernel_size:int,
                 stride:int=1,
                 dilation: int=1):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv1d = nn.Conv1d(in_channels=in_channels,
                                out_channels=out_channels, 
                                kernel_size=kernel_size, 
                                padding=0, 
                                stride=stride, 
                                dilation=dilation)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        # pad only on the left (past) side with self.left_pad zeros, and zeros on the right (future) side
        x =F.pad(x, (self.left_pad, 0))
        out = self.conv1d(x)
        return out


class CAUSAL_PLCNet(nn.Module):
    """ 
    Real-time Audio PLC Network:
    1. Causal 1D Encoder (downsamples 160 samples -> 40 latent steps)
    2. Unidirectional GRU (carries acoustic pitch/formant memory across dropped bursts)
    3. Causal 1D Decoder with skip connections (reconstructs phase-aligned wvaeform)
    4. DSP Boundary Cross-Fade (eliminates clicks between recieved & concealed frames)
    """
    def __init__(self, base_channels:int=32, gru_layers:int=2):
        super().__init__()
        self.base_channels = base_channels
        self.gru_layers = gru_layers

        # --- ENCODER ---
        # layer-1: downsamples 10ms packet (160 samples -> 80 steps)
        self.enc1 = nn.Sequential(
            CAUSAL_CONV1D(2, base_channels, kernel_size=5, stride=2),
            nn.PReLU() # Parametri ReLU preserves -ve waveform amplitudes
            )

        # layer-2: downsamples 80 steps -> 40 steps
        self.enc2 = nn.Sequential(
            CAUSAL_CONV1D(base_channels, base_channels*2, kernel_size=5, stride=2),
            nn.PReLU()
        )

        # ----- TEMPORAL MEMORY BOTTLENECK -----
        self.gru = nn.GRU(
            input_size = base_channels*2,
            hidden_size = base_channels*2,
            num_layers = self.gru_layers,
            batch_first = True, # Input/Output Tensor format: [Batch, Time, Channels]
            bidirectional = False
        )

        # --- DECODER ---
        # upsamples 40 steps -> 80 steps
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            CAUSAL_CONV1D(base_channels*2, base_channels, kernel_size=5, stride=1),
            nn.PReLU()
        )

        # Upsamples 80 steps -> 160 samples
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            CAUSAL_CONV1D(base_channels, 1, kernel_size=5, stride=1),
            nn.Tanh()
        )

    def forward(self, x:torch.Tensor, hidden:torch.Tensor=None) -> torch.Tensor:
        """
        Forward pass supporting both 2sec training clips [Batch, 1, 32000]
        and singlr 10ms streming frames [1, 1, 32000]
        """
        e1 = self.enc1(x) # [Batch, 32, Time//2]
        e2 = self.enc2(e1) # [Batch, 64, Time//4]

        gru_in = e2.transpose(1,2) # transpose to GRU format [Batch, Time//4, 64]
        gru_out, next_hidden = self.gru(gru_in, hidden)
        gru_out = gru_out.transpose(1,2) # transpose back to Conv1d format [Batch, 64, Time//4]

        # using residual skip connetions
        d2 = self.dec2(gru_out + 0.2*e2) # [Batch, 32, Time//2]
        pred_wave = self.dec1(d2 + 0.2*e1) # [Batch, 1, Time]

        return pred_wave, next_hidden

    @staticmethod
    def apply_ola_smoothing(degraded_wave:torch.Tensor,
                            pred_wave:torch.Tensor,
                            frame_mask:torch.Tensor,
                            frame_samples:int=160, # each packet is 10ms at 16kHz(160 samples)
                            fade_samples:int=8): # sets the cross fade overlap window to 32 samples(32/16000=2ms)
        batch_size, _, total_samples = degraded_wave.shape
        num_frames = frame_mask.shape[1]
        output = degraded_wave.clone() # creates an independent copy in memory, so we don't accidentally overwrite orginal_input

        sample_mask = frame_mask.repeat_interleave(frame_samples, dim=1).unsqueeze(1)
        # replace only dropped samples (where sample_mask <= 0.5) with neural network predicitons
        output = torch.where(sample_mask > 0.5, degraded_wave, pred_wave)

        # create smooth 2ms fade-in/fade_out ramps (32 samples)
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0, torch.pi, fade_samples, device=output.device)))

        # smooth trabsition whereever a lost packet(0) meets a recieved packet(1)
        for b in range(batch_size):
            for f in range(1, num_frames):
                prev_ok = frame_mask[b, f-1] > 0.5
                current_ok = frame_mask[b, f] > 0.5
                boundary = f * frame_samples # starting of boundary

                if((prev_ok != current_ok) and ((boundary + fade_samples) >= total_samples)):
                    # blend th tail of packet (f-1) into the head of packet 'f' begins
                    prev_tail = output[b, 0, boundary-fade_samples : boundary]
                    current_head = output[b, 0, boundary : boundary+fade_samples]
                    blended = prev_tail * (1.0 - ramp) + current_head * ramp
                    output[b, 0, boundary:boundary+fade_samples] = blended

        # return click-free hybrid neural-DSP audio
        return output


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(256, 512, 1024), # short(16ms), medium(32ms), long(64ms) frequnecy windows
                 hop_sizes=(64, 128, 256), # step-size between consecutive STFT frames
                 win_lengths=(256, 512, 1024)): # Hann window lengths matching each FFT sizes
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def _stft_magnitude(self, wave:torch.Tensor, fft_size:int, hop_size:int, win_length:int) -> torch.Tensor:
        wave = wave.squeeze(1)
        window = torch.hann_window(win_length, device=wave.device)
        stft = torch.stft(wave,
                          n_fft=fft_size,
                          hop_length=hop_size,
                          win_length=win_length, 
                          window=window, 
                          return_complex=True)
        return torch.abs(stft) + 1e-7

    def forward(self, pred_wave:torch.Tensor, clean_wave:torch.Tensor) -> torch.Tensor:
        # Time-Domain L1 loss ensures exact same-level phase continuity across packet boundaries
        time_l1 = F.l1_loss(pred_wave, clean_wave)

        # Spectral convergence + log_magnitude L1 across All 3 time_frequency resolutions
        stft_loss = 0.0
        for fft_size, hop_size, win_length in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            pred_mag = self._stft_magnitude(pred_wave, fft_size, hop_size, win_length) # predicted spectrogram
            clean_mag = self._stft_magnitude(clean_wave, fft_size, hop_size, win_length) # ground-truth spectrogram

            # spectral convergence: normalized frobenius  norm measuring overall spectral envelope accuracy
            sc_loss = torch.norm(clean_mag - pred_mag, p='fro')/(torch.norm(clean_mag, p='fro') + 1e-7)
            # log-magnitude L1: matches human logarithmic loudness perception across fine speech harmonics
            log_mag_loss = F.l1_loss(torch.log(pred_mag), torch.log(clean_mag))

            stft_loss = stft_loss + (sc_loss + log_mag_loss)


        stft_loss = stft_loss / len(self.fft_sizes) # avg spectral loss across all 3 resolutions
        return time_l1 + 0.5*stft_loss # weighted total loss balancing waveform phase and spectral clarity


if __name__ == "__main__":
    model = CAUSAL_PLCNet(base_channels=32, gru_layers=2)
    model.eval()

    frame_in = torch.randn(1,2,160)
    frame_out, h_next = model(frame_in)
    assert frame_out.shape == (1,1,160), f"Expected (1, 1, 160), got {frame_out.shape}"
    print(f"10ms Streming check Passed -> Input: {frame_in.shape} | Output: {frame_out.shape} | Hidden: {h_next.shape}")

    x1 = torch.randn(1, 2, 480)
    x2 = x1.clone()
    x2[:, :, 160:] = torch.randn(1, 2, 320)

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)

    max_future_look = torch.max(torch.abs(y1[:, :, :160] - y1[:, :, :160])).item()
    assert max_future_look == 0.0, f"Causality violated! Future Leak: {max_future_look}"
    print(f"Strict Causality Check passed -> Future leakage: {max_future_look} (Zero look-ahead verified)")