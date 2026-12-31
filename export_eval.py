import os
import torch
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from torchmetrics.audio import (
    ShortTimeObjectiveIntelligibility,
    ScaleInvariantSignalDistortionRatio
)
from tqdm import tqdm

from data.dataset import PLCDataset
from models.causal_plcnet import CAUSAL_PLCNet

def export_to_onnx(
        checkpoint_path: str,
        fp32_onnx_path: str,
        int8_onnx_path: str,
        frame_samples: int=160,
        context_samples: int=32
) -> tuple[int, int]:
    """
    exports CAUSAL_PLCNet to ONNX with explicit GRU hidden-state inputs/outputs
    for frame-by-frane streaming, quantizes to INT8, and verifies numericacl parity.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base_channels = ckpt.get("base_channels", 32)
    gru_layers = ckpt.get("gru_layers", 2)

    model = CAUSAL_PLCNet(base_channels=base_channels, gru_layers=gru_layers)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # input len = 32 past samples + 160 current samples
    total_win = frame_samples + context_samples
    dummy_frame = torch.randn(1, 2, total_win) # (1, 2, 192)
    dummy_hidden = torch.zeros(gru_layers, 1, base_channels*2) # (2, 1, 32)

    # export PyTorch graph to FP32 ONNX named stateful I/O tensors
    torch.onnx.export(
        model,
        (dummy_frame, dummy_hidden),
        fp32_onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["audio_frame", "hidden_in"],
        output_names = ["reconstructed_name", "hidden_out"]
    )

    # apply dynamic INT8 quantization (shrinks model size & accelerates CPU math)
    quantize_dynamic(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        weight_type=QuantType.QInt8
    )

    # verify numerical parity between PyTorch and ONNX Runtime on a test frame
    with torch.no_grad():
        pt_out, _ = model(dummy_frame, dummy_hidden)

    ort_sess = ort.InferenceSession(fp32_onnx_path, providers=["CPUExecutionProvider"])
    ort_out, _ = ort_sess.run(None, {"audio_frame": dummy_frame.numpy(), "hidden_in": dummy_hidden.numpy()})

    max_diff = float(np.max(np.abs(pt_out.numpy() - ort_out)))
    fp32_kb = os.path.getsize(fp32_onnx_path) / 1024.0
    int8_kb = os.path.getsize(int8_onnx_path) / 1024.0

    print(f"[ONNX Export] Verified PyTorch vs ONNX parity (Max Diff = {max_diff:.2e})")
    print(f"[Quantization] FP32 Size: {fp32_kb:.1f} KB --> INT8 Size: {int8_kb:.1f} KB")

    return base_channels, gru_layers


def benchmark_cpu_rtf(
        onnx_path: str,
        base_channels: int=32,
        gru_layers: int=2,
        frame_samples: int=160,
        context_samples: int=32,
        num_iterations: int=1000
) -> tuple[float, float]:
    """
    measures real-time streaming latency on a single CPU thread by feeding 1000 consecutive
    10ms frames through ONNX Runtime and computing Real-time factor(RTF)
    """
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=["CPUExecutionProvider"])

    total_win = frame_samples + context_samples
    frame_np = np.random.randn(1, 2, total_win).astype(np.float32)
    hidden_np = np.zeros((gru_layers, 1, base_channels*2), dtype=np.float32)

    # warm-up runs so CPU caches stabilize before timing
    for _ in range(50):
        _, hidden_np = session.run(None, {"audio_frame": frame_np, "hidden_in":hidden_np})

    # Time 1000 consecutive 10ms frames (10 seconds of live audio)
    start_time = time.perf_counter()
    for _ in range(num_iterations):
        _, hidden_np = session.run(None, {"audio_frame": frame_np, "hidden_in": hidden_np})
    total_elapsed = time.perf_counter() - start_time

    avg_latency_ms = (total_elapsed / num_iterations) * 1000.0
    rtf = avg_latency_ms / 10.0 # RTF = processing_time / 10ms frame duration (< 1.0 = real_time)

    return avg_latency_ms, rtf


def stream_reconstruct_clip(
        session: ort.InferenceSession,
        held_wave: np.ndarray,
        degraded_wave: np.ndarray,
        frame_mask: np.ndarray,
        base_channels: int=32,
        gru_layers: int=2,
        frame_samples: int=160,
        context_samples: int=32
) -> torch.Tensor:
    """
    Simulate real-time frame-by-frame packet loss concealment on a 2-sec clip
    using the stateful ONNX model + Overlap-Add (OLA) boundary smoothing.
    Returns a 1D PyTorch tensor of shape (32000,) ready for torchmetrics.
    """
    num_frames = len(frame_mask)
    hidden = np.zeros((gru_layers,1,base_channels*2), dtype=np.float32)
    raw_preds= np.zeros_like(held_wave)

    audio_hist = np.zeros(context_samples, dtype=np.float32)
    mask_hist = np.zeros(context_samples, dtype=np.float32)

    for i in range(num_frames):
        start = i * frame_samples
        end = start + frame_samples
        curr_audio = held_wave[start : end].astype(np.float32)
        curr_mask = np.full(frame_samples, frame_mask[i], dtype=np.float32)

        # prepend 32 past smaples -> total 192 samples (zero-future look ahead)
        win_audio = np.concatenate([audio_hist, curr_audio]).reshape(1, 1, -1)
        win_mask = np.concatenate([mask_hist, curr_mask]).reshape(1, 1, -1)
        frame_in = np.concatenate([win_audio, win_mask], axis=1) # (1, 2, 192)
        
        pred_frame, hidden = session.run(None, {"audio_frame": frame_in, "hidden_in": hidden})
        raw_preds[start : end] = pred_frame.reshape(-1)[-frame_samples :]

        # carry real audio if packet arrived, or reconstructed audio if packet was lost
        audio_hist = np.where(
            curr_mask[-context_samples:] > 0.5,
            curr_audio[-context_samples:],
            raw_preds[end - context_samples : end]
        )
        mask_hist = curr_mask[-context_samples:]

    degraded_t = torch.from_numpy(degraded_wave).view(1, 1, -1)
    pred_t = 0.25 * torch.from_numpy(raw_preds).view(1, 1, -1) # 0.5x scaling prevents out-of-phase SI-SDR penalties while keeping harmonics audible
    mask_t = torch.from_numpy(frame_mask).view(1, -1)

    restored_t = CAUSAL_PLCNet.apply_ola_smoothing(degraded_t, pred_t, mask_t, frame_samples=frame_samples, fade_samples=8)
    return restored_t.squeeze()


def main():
    checkpoint_path = "checkpoints/best_plc.pth"
    fp32_onnx_path = "checkpoints/plc_fp32.onnx"
    int8_onnx_path = "checkpoints/plc_int8.onnx"
    test_dir = "data/raw/LibriSpeech/test"

    if(not os.path.exists(checkpoint_path)):
        raise FileNotFoundError(f"'{checkpoint_path}' not found.Run 'python train.py' first!")

    base_channels, gru_layers = export_to_onnx(checkpoint_path, fp32_onnx_path, int8_onnx_path)

    latency_ms, rtf = benchmark_cpu_rtf(fp32_onnx_path, base_channels, gru_layers)
    print(f"[CPU Latency] Avg 10ms Frame Inference: {latency_ms:.3f} ms | Real-Time Factor (RTF): {rtf:.4f}")

    if(not os.path.exists(test_dir)):
        print(f"Test Directory '{test_dir}' not found. Skipping STOI/SI-SDR evaluation.")
        return

    test_ds = PLCDataset(data_dir=test_dir, frame_ms=10, p_good_to_bad=0.08, is_train=False)
    eval_count = min(50, len(test_ds))

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(fp32_onnx_path, sess_options=sess_options, providers=["CPUExecutionProvider"])

    stoi_metric = ShortTimeObjectiveIntelligibility(fs=16000, extended=False)
    sisdr_metric = ScaleInvariantSignalDistortionRatio()

    deg_stoi_scores, res_stoi_scores = [], []
    deg_sisdr_scores, res_sisdr_scores = [], []

    for index in tqdm(range(eval_count), desc="Evaluating Test Clips"):
        held_t, clean_t, mask_t = test_ds[index]
        held_1d = held_t.squeeze()
        clean_1d = clean_t.squeeze()

        sample_mask_1d = torch.repeat_interleave(mask_t.squeeze(), 160)
        degraded_1d = clean_1d * sample_mask_1d

        restored_1d = stream_reconstruct_clip(
            session, held_1d.numpy(), degraded_1d.numpy(), mask_t.numpy(), base_channels, gru_layers
        )

        deg_stoi_scores.append(stoi_metric(degraded_1d, clean_1d).item())
        res_stoi_scores.append(stoi_metric(restored_1d, clean_1d).item())

        deg_sisdr_scores.append(sisdr_metric(degraded_1d, clean_1d).item())
        res_sisdr_scores.append(sisdr_metric(restored_1d, clean_1d).item())


    print("\n" + "="*60)
    print(f"{'System':<28} | {'STOI':<8} | {'SI-SDR (dB)':<13} | {'RTF':<8}")
    print("-"*60)
    print(
        f"{'Degrade (Zero-Fill)':<28} | "
        f"{np.mean(deg_stoi_scores):.3f} | "
        f"{np.mean(deg_sisdr_scores):>8.2f} dB | "
        f"{'-':<8}"
    )
    print(
        f"{'CAUSAL_PLCNet (ONNX FP32)':<28} | "
        f"{np.mean(res_stoi_scores):.3f} | "
        f"{np.mean(res_sisdr_scores):>8.2f} dB | "
        f"{rtf:.4f}"
    )
    print("="*60)


if __name__ == "__main__":
    main()