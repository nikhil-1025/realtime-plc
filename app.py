import io
import os
import glob
import time
import wave
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, spectrogram
import matplotlib.pyplot as plt
import onnxruntime as ort
import streamlit as st

def load_audio_16k(file_source) -> np.ndarray:
    """
    loads an uploaded ausio file or disk path, converts stereo to mono,
    resamples to 16,000Hz, pds/crops cleanly to an exact multiplt of 160 samples (10ms),
    and normalizes peak amplitude to 0.9
    """
    waveform, sr = sf.read(file_source, dtype='float32')

    if(waveform.ndim > 1):
        waveform = np.mean(waveform, axis=1)

    if(sr != 16000):
        gcd = np.gcd(sr, 16000)
        waveform = resample_poly(waveform, up=16000//gcd, down=sr//gcd).astype(np.float32)

    max_samples = 16000*4 # 4 sec audio
    if(len(waveform) >max_samples):
        waveform = waveform[:max_samples]

    rem = len(waveform) % 160
    if(rem != 0):
        waveform = np.pad(waveform, (0, 160-rem)) # pad right edge so total samples divide evenly into 10ms frames (160 samples)

    peak = np.max(np.abs(waveform))
    if(peak > 0):
        waveform = (waveform/peak) * 0.9 # normalize peak amplitude to [-0.9, 0.9]

    return waveform.astype(np.float32)

def simulate_burst_loss(clean_wave:np.ndarray,
                        target_loss_percentage:int=20,
                        avg_burst_ms:int=40,
                        seed:int=42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a Gilbert-Elliot 2-state Markov chain mask across 10ms (160 samples)
    Returns (degraded_Wave, frame_mask)
    """
    rng = np.random.default_rng(seed)
    frame_samples = 160
    num_frames = len(clean_wave)//frame_samples

    # convert user slider values (loss % and burst length in ms) into Markov transition probabilities
    p_bad_to_good = min(0.95, 10.0/max(10, avg_burst_ms))
    loss_rate = target_loss_percentage/100.0
    p_good_to_bad = (loss_rate * p_bad_to_good)/max(0.05, (1.0 - loss_rate))

    mask = np.ones(num_frames, dtype=np.float32)
    in_bad = False

    for i in range(num_frames):
        if(in_bad):
            mask[i] = 0.0
            if(rng.random() < p_bad_to_good):
                in_bad = False
        else:
            if(rng.random() < p_good_to_bad):
                in_bad = True
                mask[i] = 0.0


    sample_mask = np.repeat(mask, frame_samples)
    degraded_wave = clean_wave * sample_mask

    return degraded_wave, mask


def apply_ola_numpy(degraded_wave: np.ndarray,
                    pred_wave: np.ndarray,
                    frame_mask: np.ndarray,
                    frame_samples: int=160,
                    fade_samples: int=8
                    ) -> np.ndarray:
    """
    Numpy implementation of hybrid Neural-DSP Overlap-Add(OLA) cross-fading:
    Keeps valid recieved packets untouched, fills lost packets with neural predicitons,
    and applies a 2ms cosne cross-fade at packet boundaries to eliminate clicks.
    """
    sample_mask = np.repeat(frame_mask, frame_samples)
    output = np.where(sample_mask > 0.5, degraded_wave, pred_wave)
    ramp = 0.5 * (1- np.cos(np.linspace(0, np.pi, fade_samples, dtype=np.float32)))

    num_frames = len(frame_mask)
    for i in range(1, num_frames):
        prev_ok = frame_mask[i-1] > 0.5
        current_ok = frame_mask[i] > 0.5
        boundary = i * frame_samples

        if((prev_ok != current_ok) and (boundary + fade_samples) <= len(output)):
            prev_tail = output[boundary-fade_samples : boundary]
            current_head = output[boundary : boundary+fade_samples]
            blended = (prev_tail * (1.0 - ramp)) + (current_head * ramp)
            output[boundary : boundary+fade_samples] = blended

    return output


@st.cache_resource
def load_onnx_session(onnx_path: str) -> ort.InferenceSession:
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=sess_options, providers=["CPUExecutionProvider"])

def run_streaming_plc(session: ort.InferenceSession,
                      degraded_wave: np.ndarray,
                      frame_mask: np.ndarray,
                      base_channels: int=32,
                      gru_layers: int=2) -> tuple[np.ndarray, float]:
    """
    processes audio strictly 10ms(160 samples) at a time through ONNX Runtime,
    carrying the GRU hidden state across packets and timing average frame latency.
    """
    frame_samples = 160
    context_samples = 32
    num_frames = len(frame_mask)
    hidden = np.zeros((gru_layers, 1, base_channels*2), dtype=np.float32)
    raw_preds = np.zeros_like(degraded_wave)

    audio_hist = np.zeros(context_samples, dtype=np.float32)
    mask_hist = np.ones(context_samples, dtype=np.float32)
    last_good = np.zeros(frame_samples, dtype=np.float32)

    t_start = time.perf_counter()
    for i in range(num_frames):
        start = i * frame_samples

        if(frame_mask[i] > 0.5):
            last_good = degraded_wave[start:start + frame_samples].astype(np.float32)
            curr_audio = last_good
        else:
            curr_audio = last_good
            
        curr_mask = np.full(frame_samples, frame_mask[i], dtype=np.float32)

        win_audio = np.concatenate([audio_hist, curr_audio]).reshape(1, 1, -1)
        win_mask = np.concatenate([mask_hist, curr_mask]).reshape(1, 1, -1)
        frame_in = np.concatenate([win_audio, win_mask], axis=1) # (1, 2, 192)
        
        pred_win, hidden = session.run(None, {"audio_frame":frame_in, "hidden_in":hidden})
        raw_preds[start : start + frame_samples] = pred_win.reshape(-1)[-frame_samples :]

        audio_hist = np.where(
            curr_mask[-context_samples:] > 0.5,
            curr_audio[-context_samples:],
            raw_preds[(start + frame_samples - context_samples) : (start + frame_samples)]
        )
        mask_hist = curr_mask[-context_samples:]
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    avg_frame_ms = elapsed_ms/num_frames
    # apply matching 0.5x scaling before OLA boundary cross-fading
    restored_wave = apply_ola_numpy(degraded_wave, 0.50*raw_preds, frame_mask, frame_samples=frame_samples, fade_samples=8)

    return restored_wave, avg_frame_ms

def wave_to_bytes(wav: np.ndarray, sr: int=16000) -> bytes:
    """ convert a 1D Numpy audio array into standard 16-bit PCM WAV bytes for st.audio()."""
    wave_1d = np.asarray(wav, dtype=np.float32).reshape(-1)
    if(wave_1d.size == 0):
        wave_1d = np.zeros(sr, dtype=np.float32)

    wave_1d = np.nan_to_num(wave_1d, nan=0.0, posinf=0.0, neginf=0.0)
    wave_1d = np.clip(wave_1d, -1.0, 1.0)
    pcm_int16 = (wave_1d * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_int16.tobytes())

    return buf.getvalue()

def plot_spectrograms(clean: np.ndarray, degraded: np.ndarray, restored: np.ndarray):
    """ renders a 3-panel spectrogram comparison highlighting vertical packet-drop gaps and neural recovery."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, sharey=True)
    titles = [
        "1. Clean Reference Speech (16 kHz)",
        "2. Degraded VoIP Stream (Black Vertical Bars = Dropped 10ms Burst Packets)",
        "3. CausalPLCNet + OLA Concealed Output (Harmonics & Formants Reconstructed)"
    ]
    signals = [clean, degraded, restored]

    for ax, sig, title in zip(axes, signals, titles):
        f, t, Sxx = spectrogram(sig, fs=16000, nperseg=256, noverlap=192)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        ax.pcolormesh(t, f/1000.0, Sxx_db, shading="gouraud", cmap="magma", vmin=-85, vmax=-15)
        ax.set_ylabel("Freq (kHz)")
        ax.set_title(title, fontsize=10, fontweight="bold")

    axes[-1].set_xlabel("Time (seconds)")
    plt.tight_layout()
    return fig



def main():
    st.set_page_config(page_title="Real-Time Audio PLC Demo", layout="wide")
    st.title("Real-Time Causal Audio Packet Loss Concealment (10ms Streaming)")
    st.caption("Hybrid Neural-DSP Engine: Causal 1D Conv + Unidirecional GRU + Overlap-Add (OLA Cross-Fading) | Quantized INT8 ONNX")

    onnx_path = "checkpoints/plc_fp32.onnx"
    if(not os.path.exists(onnx_path)):
        st.error(f"Model '{onnx_path}' not found! Run 'python train.py'")
        st.stop()

    session = load_onnx_session(onnx_path)


    # --- SIDEBAR CONTROLS ---
    st.sidebar.header("Network Simulation Controls")
    loss_percentage =st.sidebar.slider("Simulated Packet Loss Rate (%)", min_value=5, max_value=45, value=20, step=5)
    burst_ms = st.sidebar.slider("Average Burst Gap Length (ms)", min_value=10, max_value=100, value=40, step=10)
    seed = st.sidebar.number_input("Network Trace Random Seed", min_value=1, max_value=999, value=42)

    # ---AUDIO SOURCE SELECTION ---
    st.subheader("1. Select or Upload Voice Input")
    uploaded_file = st.file_uploader("Upload a speech WAV/FLAC file", type=["wav", "flac"])

    clean_wave = None
    if(uploaded_file is not None):
        clean_wave = load_audio_16k(uploaded_file)
    else:
        sample_files = sorted(glob.glob("data/raw/LibriSpeech/test/**/*.flac", recursive=True))
        if(sample_files):
            selected = st.selectbox(
                "Or pick a sample utterance from LibriSpeech test-clean.",
                sample_files,
                format_func=lambda p: os.path.basename(p)
            )
            clean_wave = load_audio_16k(selected)
        else:
            st.info("Upload a.wav/.flac speech file above to test packet loss concealment.")
            st.stop()

    # --- RUN PACKET LOSS SIMULATION & STREAMING CONCEALMENT ---
    degraded_wave, frame_mask = simulate_burst_loss(clean_wave, target_loss_percentage=loss_percentage, avg_burst_ms=burst_ms, seed=seed)
    restored_wave, avg_frame_ms = run_streaming_plc(session, degraded_wave, frame_mask)

    actual_loss = (1.0 - np.mean(frame_mask)) * 100.0
    rtf = avg_frame_ms/10.0

    # --- METRICS BANNER ---
    st.subheader("2. Real-Time Edge Performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Actual Burst Loss", f"{actual_loss:.1f}%")
    m2.metric("Algorithmic Frame Size", "10.0 ms (160 samples)")
    m3.metric("CPU Inference / Frame", f"{avg_frame_ms:.3f} ms")
    m4.metric("Reaal-Time Factor (RTF)", f"{rtf:.4f}", delta="Real-Time (< 1.0)" if rtf<1.0 else "Too Slow")


    # --- AUDIO PLAYERS ---
    st.subheader("3. Listen & compare (Before vs. After Concealment)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Clean Reference**")
        st.audio(wave_to_bytes(clean_wave), format="audio/wav")
    with c2:
        st.markdown("**Degraded (Choppy Zero-Fill)**")
        st.audio(wave_to_bytes(degraded_wave), format="audio/wav")
    with c3:
        st.markdown("**Restored (CausalPLCNet + OLA)**")
        st.audio(wave_to_bytes(restored_wave), format="audio/wav")

    # --- SPECTROGRAM COMPARISON ---
    st.subheader("4. Time-Frequency Spectrogram Recovery")
    fig = plot_spectrograms(clean_wave, degraded_wave, restored_wave)
    st.pyplot(fig)


if __name__ == "__main__":
    main()