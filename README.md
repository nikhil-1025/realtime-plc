            *** Real-Time Causal Audio Packet Loss Concealment (10ms Streaming) ***
            ------------------------------------------------------------------------


A lightweight, codec-agnostic Hybrid Neural-DSP Packet Loss Concealment (PLC) engine designed for ultra-low-latency VoIP, contact center, and real-time voice AI pipelines. Combines strict causal 1D convolutions, a stateful unidirectional GRU, a 2.0 ms causal ring buffer, Sample-and-Hold packet carry, and Overlap-Add (OLA) boundary smoothing—exported to a 56.8 KB fused ONNX model running at 0.765 ms per 10 ms frame (RTF = 0.0765) on a single CPU thread.

=========================================================================================================

** Problem Statement

In real-time VoIP and cellular voice calls, network congestion causes burst packet drops (10 ms–100 ms) that create harsh robotic stuttering and hurt downstream Automatic Speech Recognition (ASR) accuracy. Traditional DSP methods (like zero-filling or simple waveform repetition) sound metallic during multi-packet bursts, while heavy non-causal deep neural networks introduce unacceptable future look-ahead latency (> 40 ms) and high CPU overhead. This system solves both problems simultaneously by combining strictly causal neural synthesis (0.0 future look-ahead) with click-free DSP boundary cross-fading inside a sub-millisecond ONNX Runtime footprint.

=========================================================================================================

** System Architecture

The engine processes incoming **10 ms wideband PCM packets (160 samples @ 16 kHz)** alongside the jitter buffer's binary packet-arrival flag and a **2.0 ms (32-sample) past-only causal ring buffer**:


   [Incoming 10ms VoIP Packet (160 samples @ 16kHz) + Jitter Buffer Mask]
                                     │
                                     ▼
   [Sample-and-Hold Carry + 2.0ms Past Ring Buffer (32 samples) -> (1, 2, 192)]
                                     │
            ┌────────────────────────┴────────────────────────┐
            ▼                                                 ▼
[Causal 1D Encoder (2-Channel)]                 (0.2x Scaled Residual Skips)
 Left-Padded CausalConv1d + PReLU                             │
            │                                                 │
            ▼                                                 │
[Stateful Unidirectional GRU] ──► Updated Hidden State (h_t)  │
 (Carries pitch & formant memory)                             │
            │                                                 │
            └────────────────────────┬────────────────────────┘
                                     ▼
                         [Causal 1D Decoder + Tanh]
                                     │
                                     ▼
                    [Hybrid Neural-DSP OLA Cross-Fader]
           (Pass-through valid packets + 0.5ms raised-cosine fade)
                                     │
                                     ▼
                    [Click-Free 10ms Reconstructed Audio]

=========================================================================================================

=> Key Engineering Highlights

• Strict Sub-10 ms Algorithmic Latency: Processes 16 kHz wideband PCM audio in 10 ms frames (160 samples) with zero future look-ahead (0.0000 future sample leakage verified via automated causality gate).
• Packet-Aware 2-Channel Streaming Input: Feeds both the incoming audio waveform with Sample-and-Hold carry (Ch0) and the jitter buffer's binary packet arrival flag (Ch1), keeping natural speech pauses silent while extrapolating dropped bursts without dead-zero encoder collapse.
• Hybrid Neural-DSP Boundary Smoothing: Keeps received packets 100% untouched, applies comfort-gain scaling on concealed frames, and blends packet transitions with a 0.5 ms (8-sample) raised-cosine Overlap-Add (OLA) cross-fade to eliminate phase clicks.
• Perceptual + Gap-Focused Training Objective: Trained on speaker-disjoint LibriSpeech splits under Gilbert-Elliott burst packet loss using Time-Domain L1 + Multi-Resolution STFT Loss (256, 512, 1024 FFT windows) combined with dropped-gap L1 and RMS energy matching penalties.
• Edge-Optimized ONNX Deployment: Exported with explicit streaming state I/O (audio_frame, hidden_in → reconstructed_frame, hidden_out) and ORT_ENABLE_ALL operator fusion—fitting completely inside CPU L1/L2 cache (56.8 KB).

=========================================================================================================

** Real-Time Edge & Speech Quality Benchmarks (Unseen Test Speakers)

Evaluated frame-by-frame (10 ms streaming) under ~25% Gilbert-Elliott burst packet loss on held-out LibriSpeech test speakers (data/raw/LibriSpeech/test/) using single-threaded ONNX Runtime CPU execution:

____________________________________________________________________________________________
| Metric                            | Score                                                 |
---------------------------------------------------------------------------------------------
| Model Footprint (ONNX FP32 Fused) | 56.8 KB                                               |
| Single-Thread CPU Frame Latency   | 0.765 ms `per 10 ms frame (>92% latency budget free)` |
| Real-Time Factor (RTF)            | 0.0765 `(13.1× faster than real time)` |
| Future Look-Ahead Leakage         | 0.0000 `(Mathematically verified strict causality)`   |
____________________________________________________________________________________________

=========================================================================================================

** Speech Quality Comparison (~25% Burst Packet Loss)

______________________________________________________________
| System                       | STOI  |  SI-SDR (dB)  | RTF    | 
--------------------------------------------------------------
| Degrade (Zero-Fill)          | 0.750 |  4.21 dB      | -      |
| CAUSAL_PLCNet (ONNX FP32)    | 0.803 |  4.15 dB      | 0.0765 |
______________________________________________________________

=========================================================================================================

** Repository Structure

RealTime-PLC/
├── data/
│   ├── raw/
│   │   └── LibriSpeech/
│   │       ├── train/          # 32 speaker-disjoint training speakers
│   │       ├── val/            # 4 speaker-disjoint validation speakers
│   │       ├── test/           # 4 held-out unseen test speakers (benchmarking & demo)
│   │       └── test-clean/     # Original LibriSpeech source corpus
│   └── dataset.py              # 16kHz PCM loader + Sample-and-Hold + Gilbert-Elliott burst simulator
├── models/
│   └── causal_plcnet.py        # 2-channel CausalConv1d + GRU + OLA smoother + Multi-Res STFT loss
├── checkpoints/
│   ├── best_plc.pt             # Trained PyTorch checkpoint
│   └── plc_fp32.onnx           # Fused stateful ONNX model (56.8 KB) for live CPU inference
├── split_data.py               # Speaker-disjoint Train / Val / Test dataset partitioner
├── train.py                    # Mixed-precision training loop with strict causality gate & gap loss
├── export_eval.py              # Stateful ONNX export, causal ring-buffer streaming & STOI/SI-SDR/RTF benchmarks
├── app.py                      # Interactive Streamlit demo with live spectrograms & audio comparison
└── requirements.txt            # Python dependencies

========================================================================================================

** Quickstart & Local Setup

=> Option A: Run the Interactive Demo Immediately (Pre-Trained ONNX Included)

Since the fused **`checkpoints/plc_fp32.onnx`** (`56.8 KB`) model is included in this repository, you can launch the Streamlit app right away and upload any `.wav` or `.flac` speech file:

```bash
git clone https://github.com
cd realtime-plc
pip install -r requirements.txt
streamlit run app.py
```
Open your browser at `http://localhost:8501` to simulate burst packet drops, listen to **Clean vs. Degraded vs. Restored** audio, and inspect time-frequency spectrogram recovery.


=> Option B: Reproduce Training & Benchmarks from Scratch (Optional)

1. Download **LibriSpeech `test-clean`** from [OpenSLR](https://openslr.org) and extract it into `data/raw/LibriSpeech/test-clean/`.
2. Install Dependencies
   ```bash
   pip install -r requirements.txt
   ```
3. Partition the 40 speakers into speaker-disjoint `train/` (32), `val/` (4), and `test/` (4) splits:
   ```bash
   python split_data.py
   ```
4. Verify strict causality (`0.0` future look-ahead) and train the model:
   ```bash
   python models/causal_plcnet.py
   python train.py
   ```
5. Export to ONNX and reproduce the CPU latency (`RTF`) and speech quality (`STOI` / `SI-SDR`) benchmarks:
   ```bash
   python export_eval.py
   ```
6. Getting final output page:
   ```bash
   python -m streamlit run app.py
   ```
========================================================================================================

** Tech Stack

• Deep Learning & Audio DSP: PyTorch, Torchaudio, TorchMetrics, SciPy, SoundFile
• Edge Deployment & Quantization: ONNX, ONNX Runtime (CPUExecutionProvider + ORT_ENABLE_ALL)
• Visualization & UI: Streamlit, Matplotlib, NumPy, tqdm

=========================================================================================================

** Future Enhancements

• Port the stateful ONNX inference pipeline to a C++ WebRTC NetEQ / AudioWorklet plugin for zero-overhead integration into live VoIP engines.
• Extend training to 48 kHz fullband speech and background-noisy call-center environments.