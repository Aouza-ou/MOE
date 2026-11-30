import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import sys
from pathlib import Path
import gc 
 
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
#sys.path.append(os.path.abspath("D:\\PROJECT_PIMPI"))
#sys.path.append(os.path.abspath("D:\\PROJECT_PIMPI\\MOE"))
# Position: training.py (Lines 9–10 and 31)
# Replace hardcoded sys.path appends and Path_data with:
BASE_DIR = Path(__file__).resolve().parents[1]
Path_data = BASE_DIR / "MOE" / "DATA" / "train.parquet"
# 1. FIXED IMPORTS: Correct paths matching modular folder layout

from MOE.Encoder.embadding.adaptive_encoder import AdaptiveSpectralEmbedding
from MOE.Encoder.embadding.dataset import SpectralCollate, SpectralDataset
from MOE.Decoder.smiles_decoder import StructuralSmilesDecoder
from MOE.Tokennizer.smiles_tokenizer import AtomLevelSmilesTokenizer
from tensorboard_helper import init_tensorboard
from MOE.MS_configration.config_loader import config
# ====================== Imports ======================================== #

# Hyperparameters & Configurations sapce
def train_pipeline():
    SMOKE_TEST = True
    SMOKE_SAMPLES = 100
    SMOKE_BATCH_SIZE = 4
    SMOKE_VAL_BATCH_SIZE = 4
    SMOKE_MAX_PEAKS = 256
    SMOKE_MAX_SMILES_LEN = 121

    DEVICE = torch.device(config.device)
    TRAINING_MODE = "encoder_only"
    BATCH_SIZE = config.training_config["batch_size"]
    VAL_BATCH_SIZE = config.training_config["val_batch_size"]
    EPOCHS = config.training_config["epochs"]
    LEARNING_RATE = config.training_config["learning_rate"]
    WEIGHT_DECAY = config.training_config["weight_decay"]
    MAX_GRAD_NORM = config.training_config["max_grad_norm"]
    


# Pull model dimensions directly from the model configs
    MAX_PEAKS = config.encoder_config["max_peaks"]
    MAX_SMILES_LEN = config.decoder_config["max_seq_len"]

    if SMOKE_TEST:
        EPOCHS = 4
        BATCH_SIZE = SMOKE_BATCH_SIZE
        VAL_BATCH_SIZE = SMOKE_VAL_BATCH_SIZE
        MAX_PEAKS = SMOKE_MAX_PEAKS
        MAX_SMILES_LEN = SMOKE_MAX_SMILES_LEN
        print(f"*** SMOKE TEST MODE ACTIVATED: Running only {EPOCHS} epochs! ***")

    #Folder where all saved models land 
    CHECKPOINT_DIR = Path("checkpoints")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("bertviz_snapshots", exist_ok=True)

    # 2. FIXED: Fit Tokenizer on your training dataset first
    print("Compiling chemical dictionary from Parquet data table...")
   # Path_data = r"D:\PROJECT_PIMPI\MOE\DATA\train.parquet"
    Path_data = config.full_data_path  # Automatically resolves the path from config.yaml

    raw_df = pd.read_parquet(Path_data, columns=["normalized_smiles"])
    tokenizer = AtomLevelSmilesTokenizer()
    tokenizer.fit_on_dataframe(raw_df["normalized_smiles"])
    vocab_size = tokenizer.vocab_size
    pad_idx = tokenizer.stoi[tokenizer.pad_token]
    
    # Free up memory from raw pandas reading
    del raw_df

    # Save the tokenizer - without it you cannot decode predictions leter.
    torch.save(
        {"stoi": tokenizer.stoi, "itos": tokenizer.itos, "vocab_size":
         tokenizer.vocab_size
         },
         CHECKPOINT_DIR / "tokenizer.pt",
    )
    print(f"--> Tokenizer saved: {CHECKPOINT_DIR / 'tokenizer.pt'}")


    # 3. FIXED DATALOADER: Inject the initialized tokenizer into the collate workflow
    print("Loading data table and preparing train/validation split...")
    dataset = SpectralDataset(parquet_path=Path_data, is_test=False)
    if TRAINING_MODE == "decoder_only":
        fp_path = CHECKPOINT_DIR / "FINGEPRINT.pt"
        print(f"Loading saved fingerprint from {fp_path}")
        save_fps = torch.load(fp_path)
        # monkey-patch the dataset to attach fingerprints 
        dataset.df["saved_fingerprints"] = [save_fps[i] for i in range(len(dataset))]

    if SMOKE_TEST:
        torch.manual_seed(42)
        indices = torch.randperm(len(dataset))[:SMOKE_SAMPLES].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"*** SMOKE TEST MODE: USING ONLY {len(dataset)} SAMPLES ***")

 
    # Calculate exact subset split integer sizes
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    # Excute the virtual split with a fixed random seed for consistent results
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size,
        val_size],
        generator=torch.Generator().manual_seed(42)

    )

    collate_fn = SpectralCollate(tokenizer=tokenizer, max_peaks=MAX_PEAKS, max_smiles_len=MAX_SMILES_LEN)
    
    train_loader = DataLoader(
       train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=VAL_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    print(f"Encoder dim: {config.encoder_config['embed_dim']} | "
               f"Decoder dim: {config.decoder_config['embed_dim']} | "  # <--- FIXED
               f"Max peaks: {config.encoder_config['max_peaks']} | "
               f"Vocab: {vocab_size}")
   
    # 4. INITIALIZE COMPLETE ARCHITECTURE(Encoder + Decoder) from config.yaml
    # =======================================
    # Grab settings from your config.yaml
    # ======================================
    enc_cfg = config.encoder_config
    dec_cfg = config.decoder_config

    encoder = AdaptiveSpectralEmbedding(
    max_peaks=enc_cfg['max_peaks'],
    embed_dim=enc_cfg['embed_dim'],
    latent_dim=enc_cfg['latent_dim'],
    num_heads=enc_cfg['num_heads'],
    dropout=enc_cfg['dropout'],
    act_type=enc_cfg['act_type'],
    peak_hidden_dim=enc_cfg['peak_hidden_dim']
    ).to(DEVICE)

    decoder = StructuralSmilesDecoder(
            vocab_size=vocab_size,
            embed_dim=dec_cfg['embed_dim'],
            num_layers=dec_cfg['num_layers'],
            num_heads=dec_cfg['num_heads'],
            dropout=dec_cfg['dropout'],
            act_type=dec_cfg['act_type']
    ).to(DEVICE)

     # Initialize TensorBoard Logging
    writer = init_tensorboard(
        log_dir="runs/spectral_smiles_experiment",
        encoder=encoder,
        decoder=decoder,
        device=DEVICE
        )
    print(f"TensorBoard activated. Using hardware accelerator: {DEVICE}")
    print(f"Log directory: {writer.log_dir}") # verify where logs actually land.

    # Gather parameters from both components for a single optimizer tracking system 
    # Options Training: "End_to_End" | "Encoder_only" | "decoder_only" 
    
    if TRAINING_MODE == "encoder_only":
        print("MODE: Encoder only - Freezing Decoder")
        for param in decoder.parameters():
            param.requires_grad = False
        all_parameters = list(encoder.parameters())
    elif TRAINING_MODE == "decoder_only":
        print("MODE: Decoder only - Freezing Encoder")
        for param in encoder.parameters():
            param.requires_grad = False
        all_parameters = list(decoder.parameters())
    else:
        print("MODE: End_to_End - Training Both")
        all_parameters = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.AdamW(all_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY) # Optimization
    
    # 5. FIXED LOSS FUNCTION: Use Cross-Entropy and ignore the [PAD] padding values
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

     # Track the best validation loss for best-model saving
    best_val_loss = float("inf")

    global_step = 0

    for epoch in range(EPOCHS):
        os.makedirs("bertviz_snapshots", exist_ok=True)  #  <- Create a directory to hold snapshots for BertViz inspection
        encoder.train()
        decoder.train()
        running_loss = 0.0

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f'EPOCH {epoch+1}/{EPOCHS}')
        for batch_idx, batch in progress_bar:
            # Extract data matrices from dataloader batch
            peaks = batch["peaks"].to(DEVICE, non_blocking=True)
            mask = batch["mask"].to(DEVICE, non_blocking=True)
            smiles_token = batch["smiles_token"].to(DEVICE, non_blocking=True) # Shape: (batch_size, max_smiles_len)
            
            optimizer.zero_grad()
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):

            # A. ENCODER STEP: Extract the fingerprint and catch the attention weights matrix
            if TRAINING_MODE == "decoder_only":
                # Load the pre-saved fingerprint for this batch
                batch_fingerprints = batch["saved_fingerprints"].to(DEVICE, non_blocking=True)
                fingerprint = batch_fingerprints
                attention_maps = None
            else:
                is_snapeshot_batch = (batch_idx == len(train_loader)- 1)
                fingerprint, attention_maps = encoder(peaks, mask=mask, return_weights= is_snapeshot_batch)

            # B. TEXT DATA PREPARATION FOR CAUSAL SEQUENCES
            # Decoder Input: drops the last token (e.g. [SOS] to penultimate token)
            decoder_input = smiles_token[:, :-1]
            # Decoder Target: shifted left by one slot (e.g. first token to [EOS])
            decoder_target = smiles_token[:, 1:]
            
            # C. CAUSAL MASK GENERATION: Keep track of target sequence length
            #seq_len = decoder_input.size(1)
            #tgt_mask = decoder.generate_causal_mask(seq_len=seq_len, device=DEVICE, dtype=torch.bool)

            # D. DECODER STEP: Compute predicted probability grids (logits)
            logits = decoder(
                tgt_tokens=decoder_input, 
                memory_fingerprint=fingerprint, 
                #tgt_mask=tgt_mask
            )

            # E. COMPLEX RESHAPING FOR TARGET LOSS ALIGNMENT
            # CrossEntropy expects predictions as shape (N, C) and targets as shape (N)
            loss = criterion(
                logits.reshape(-1, vocab_size), 
                decoder_target.reshape(-1)
            )
            
        # Optimization block Back pass
        loss.backward()
        # Gradient clipping to protect model weights from exploding
        torch.nn.utils.clip_grad_norm_(all_parameters, max_norm=MAX_GRAD_NORM)
        optimizer.step()
            
            
        running_loss += loss.item()
        global_step += 1
  
        # Log step metrics to TensorBoard every 10 steps
        if batch_idx % 100 == 0:
                writer.add_scalar("Loss/Train_Step", loss.item(), global_step)
                #writer.flush()
                progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

        if batch_idx == len(train_loader) -1:
                snapshot_path=f"bertviz_snapshots/attention_epoch_{epoch+1}.pt"
                torch.save({
                     "attention": attention_maps.detach().cpu(),
                     "peaks": peaks.detach().cpu(),
                     "smiles": batch.get("smiles", None)
                }, snapshot_path)
                print(f"--> Saved BertViz matrix snapshot to: {snapshot_path}")

        # Summary Metrics per Epoch
    epoch_loss = running_loss / len(train_loader)
    writer.add_scalar("Train/Epoch_Loss", epoch_loss, global_step)
    print(f"=== Epoch {epoch+1} Complete. Average Loss: {epoch_loss:.4f} ===")

        # ==================== VALIDATION ====================
    encoder.eval()
    decoder.eval()
    val_loss = 0.0
    val_bar = tqdm(val_loader, desc=f'VALIDATING {epoch+1}/{EPOCHS}')

    with torch.no_grad():
          with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            for val_batch in val_bar:
                peaks = val_batch["peaks"].to(DEVICE, non_blocking=True)
                mask = val_batch["mask"].to(DEVICE, non_blocking=True)
                smiles_token = val_batch["smiles_token"].to(DEVICE, non_blocking=True)
                # Mode aware validation
                if TRAINING_MODE == "decoder_only":
                    fingerprint = val_batch["saved_fingerprints"].to(DEVICE, non_blocking=True)
                else:
                    fingerprint, _ = encoder(peaks, mask=mask)
                # Forward pass only
                decoder_input = smiles_token[:, :-1]
                decoder_target = smiles_token[:, 1:]

                #seq_len = decoder_input.size(1)
                #tgt_mask = decoder.generate_causal_mask(seq_len=seq_len, device=DEVICE, dtype=torch.bool)

                logits = decoder(
                    tgt_tokens=decoder_input,
                    memory_fingerprint = fingerprint,
                    #tgt_mask=tgt_mask
                )

                loss = criterion(logits.reshape(-1, vocab_size), decoder_target.reshape(-1))
                val_loss += loss.item() # Accumulate loss for each batch
                val_bar.set_postfix({"Val_Loss": f"{loss.item():.4f}"})
        
    # Log mid-epoch validation loss to TensorBoard using the exact same global_step
    avg_val_loss = val_loss / len(val_loader)
    writer.add_scalar("Val/Epoch_Loss", avg_val_loss, epoch+1)
    print(f"--> Validation Loss for Epoch {epoch+1}: {avg_val_loss:.4f}")

        # VRAM SAFEGUARD: Clear temporary validation cache debris
    torch.cuda.empty_cache()
    gc.collect()

        # ============== MODEL SAVING =========================

        # Save a checkpoint every epoch full traning sate,  resumable
    checkpoint = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": epoch_loss,
            "val_loss": avg_val_loss,
            "best_val_loss": best_val_loss,
        }
    epoch_path = CHECKPOINT_DIR / F"model_epoch_{epoch+1}.pt"
    torch.save(checkpoint, epoch_path)
    print(f"--> Checkpoint saved: {epoch_path}")

    if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = CHECKPOINT_DIR / "PIMPI.pt"
            torch.save(
                 {
                   "epoch": epoch + 1,
                   "encoder_state_dict": encoder.state_dict(),
                   "decoder_state_dict": decoder.state_dict(),
                   "tokenizer_vocab": {"stoi": tokenizer.stoi, "itos": tokenizer.itos},
                   "vocab_size": vocab_size,
                   "val_loss": avg_val_loss,
                },
                best_path,
            )
            print(f"--> .New best model saved (val_loss={avg_val_loss:.4f}), {best_path}")

        # VRAM SAFEGUARD: Clear temporary validation cache debris
    torch.cuda.empty_cache()
    gc.collect()

         # Switch back to training mode immediately
    encoder.train()
    decoder.train()
        
        # Save fingerprients only after encoder training is complete. 
    if TRAINING_MODE == "encoder_only":
            print("Saving fingerprint for decoder-only training...")
            encoder.eval()
            fingerprint_loader = DataLoader(
                dataset,
                batch_size=BATCH_SIZE *2,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=4,
                pin_memory=True
            )

            all_fingerprints = []
            with torch.no_grad():
             with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
              for save_batch in tqdm(fingerprint_loader, desc='saved_fingerprints'):
                  p = save_batch['peaks'].to(DEVICE, non_blocking=True)
                  m = save_batch['mask'].to(DEVICE, non_blocking=True)
                  fp, _ = encoder(p,mask=m)
                  all_fingerprints.append(fp.cpu())
        # Save as a tensor of shape (num_samples, embed_dim)
            all_fingerprints = torch.cat(all_fingerprints, dim=0)
            torch.save(all_fingerprints, CHECKPOINT_DIR/"FINGERPRINT.pt")
            print(f"Save {all_fingerprints.shape[0]} fingerprint to {CHECKPOINT_DIR}")

    writer.close()
    print("Complete Encoder-Decoder Training Cycle Finished Successfully.")
# tensorboard --logdir=runs

if __name__ == "__main__":
    train_pipeline()
