import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data.dataset import PLCDataset
from models.causal_plcnet import CAUSAL_PLCNet, MultiResolutionSTFTLoss

def verify_model_causality(model:nn.Module, device:torch.device) -> None:
    """
    Engineering Gate: Proves mathematically that changing future audio samples(after 10ms/160 samples)
    produces Zero change (0.0) in past outputs.
    """
    model.eval()
    x1 = torch.randn(1, 2, 480, device=device)
    x2 = x1.clone()
    x2[:, :, 160:] = torch.randn(1, 2, 320, device=device)

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)

    max_leak = torch.max(torch.abs(y1[:, :, :160] - y2[:, :, :160])).item()
    assert max_leak == 0.0, f"Causality check failed! Future leakage: {max_leak}"
    print(f"[Verified] Strict Causality Gate Passed (Future leakage = {max_leak})")


def train_one_epoch(model:nn.Module,
                    loader: DataLoader,
                    criterion: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler,
                    device: torch.device,
                    epoch: int) -> float:
    model.train() # enable training mode
    running_loss = 0.0
    use_amp = (device.type == "cuda")

    progress = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False) # Terminal Progress Bar
    for held_wave, clean_wave, frame_mask in progress:
        held_wave = held_wave.to(device)
        clean_wave = clean_wave.to(device)
        frame_mask = frame_mask.to(device)

        # expand frame mask (B, 200) -> (B, 1, 32000): weight 1.0 on recieved audio, 15.0 on lost packets
        sample_mask = frame_mask.repeat_interleave(160, dim=1).unsqueeze(1)
        drop_only_mask = 1.0 - sample_mask
        model_in = torch.cat([held_wave, sample_mask], dim=1) # (batch, 2, 32000)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred_wave, _ = model(model_in)
            base_loss = criterion(pred_wave, clean_wave)
            gap_l1_loss = torch.nn.functional.l1_loss(pred_wave * drop_only_mask, clean_wave * drop_only_mask)
            
            # force predicted speech inside dropped gaps to match true vocal RMS loudness
            pred_rms = torch.sqrt(torch.mean((pred_wave * drop_only_mask)**2, dim=-1) + 1e-7)
            clean_rms = torch.sqrt(torch.mean((clean_wave * drop_only_mask)**2, dim=-1) +1e-7)
            energy_loss = torch.nn.functional.l1_loss(pred_rms, clean_rms)

            loss = base_loss + 4.0 * gap_l1_loss + 8.0 * energy_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}") # display live bacth loss in progress bar

    return running_loss/len(loader) # return avg training loss for this epoch

@torch.no_grad()
def validate(model:nn.Module,
             loader: DataLoader,
             criterion: nn.Module,
             device: torch.device,
             epoch:int) -> float:
    model.eval()
    val_loss = 0.0
    use_amp = (device.type == "cuda")

    progress = tqdm(loader, desc=f"Epoch {epoch} [Val]", leave=False)

    for degraded_wave, clean_wave, frame_mask in progress:
        degraded_wave = degraded_wave.to(device)
        clean_wave = clean_wave.to(device)
        frame_mask = frame_mask.to(device)

        sample_mask = frame_mask.repeat_interleave(160, dim=1).unsqueeze(1)
        model_in = torch.cat([degraded_wave, sample_mask], dim=1)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred_wave, _ = model(model_in)
            loss = criterion(pred_wave, clean_wave)
        
        val_loss += loss.item()

    return val_loss/len(loader) # return avg val_loss


def main():
    # --- Hyperparameters & Paths ---
    train_data_dir = "data/raw/LibriSpeech/train"
    val_data_dir = "data/raw/LibriSpeech/val"
    checkpoint_path = "checkpoints/best_plc.pth"

    bacth_size = 32
    epochs = 25
    learning_rate = 1.5e-3
    base_channels = 32
    gru_layers = 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training CausalPLCNet on device: {device}")

    # --- Dataset & DataLoader ---
    if(not os.path.exists(train_data_dir) or not os.path.exists(val_data_dir)):
        raise FileNotFoundError(f"Missing '{train_data_dir}' or '{val_data_dir}'! Run 'python split_data.py' first.")

    train_ds = PLCDataset(data_dir=train_data_dir, frame_ms=10, p_good_to_bad=0.08, is_train=True)
    val_ds = PLCDataset(data_dir=val_data_dir, frame_ms=10, p_good_to_bad=0.08, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=bacth_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bacth_size, shuffle=False)
    print(f"Loaded Speaker-Disjoint Splits -> Train clips: {len(train_ds)} | Val clips: {len(val_ds)}")

    # --- model, loss, optimizer, scheduler ---
    model = CAUSAL_PLCNet(base_channels=base_channels, gru_layers=gru_layers).to(device)
    verify_model_causality(model, device) # confirm zero future-frame leakage before training begins

    criterion = MultiResolutionSTFTLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    # reduce lr by half if validaiton loss stops improving for 3 consecutive epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # --Training Loop ---
    os.makedirs("checkpoints", exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs+1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
        val_loss = validate(model, val_loader, criterion, device, epoch)
        scheduler.step(val_loss) # adjust lr based on validation performance

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss:{train_loss:.4f} | Val Loss:{val_loss:.4f} | LR:{current_lr:.6f}")

        # save checkpoint whenever val_loss reaches a new minimum
        if(val_loss < best_val_loss):
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch":epoch,
                    "model_state_dict":model.state_dict(),
                    "val_loss":best_val_loss,
                    "base_channels":base_channels,
                    "gru_layers":gru_layers
                },
                checkpoint_path
            )
            print(f"   --> Saved new best model to '{checkpoint_path}' (Val loss:{best_val_loss:.4f})")


if __name__ == "__main__":
    main()