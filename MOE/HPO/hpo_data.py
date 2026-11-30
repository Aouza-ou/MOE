import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from tqdm import tqdm

# 1. FIXED IMPORTS: Use absolute paths matching your training script
from MOE.Tokennizer.smiles_tokenizer import AtomLevelSmilesTokenizer
from MOE.Encoder.embadding.dataset import SpectralCollate, SpectralDataset
from MOE.MS_configration.config_loader import config


def prepare_tokenizer_and_subset():
    """Fits tokenizer on FULL data, prepares for fast HPO."""
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Fit Tokenizer on FULL data (CPU task, do this once)
    if not config.tokenizer_path.exists():
        print("Fitting tokenizer on full dataset...")
        raw_df = pd.read_parquet(config.full_data_path, columns=["normalized_smiles"])
        tokenizer = AtomLevelSmilesTokenizer()
        tokenizer.fit_on_dataframe(raw_df["normalized_smiles"])
        torch.save({"stoi": tokenizer.stoi, "itos": tokenizer.itos, "vocab_size": tokenizer.vocab_size}, config.tokenizer_path)
        del raw_df
    else:
        tok_data = torch.load(config.tokenizer_path, weights_only=False)
        tokenizer = AtomLevelSmilesTokenizer()
        tokenizer.stoi, tokenizer.itos, tokenizer.vocab_size = tok_data["stoi"], tok_data["itos"], tok_data["vocab_size"]
    
    return tokenizer


def pre_tokenize_hpo_subset(tokenizer, subset_size=None):
    """Pre-tokenize the HPO subset ONCE and cache to disk."""
    cache_path = config.checkpoint_dir / f"hpo_pretokenized_{subset_size}.pt"
    
    # If cache exists, load it instantly
    if cache_path.exists():
        print(f"Loading cached pre-tokenized data from {cache_path}")
        return torch.load(cache_path, weights_only=False)
    
    print(f"Pre-tokenizing {subset_size} samples (one-time cost)...")
    dataset = SpectralDataset(
        parquet_path=config.subset_data_path,
        is_test=False  #  Fixed: was "it_test"
    )
    
    if subset_size is not None and subset_size < len(dataset):
        torch.manual_seed(42)
        indices = torch.randperm(len(dataset))[:subset_size].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
    
    # Tokenize every sample once
    all_peaks = []
    #all_masks = []
    all_tokens = []
    
    #max_peaks = config.encoder_config["max_peaks"]
    max_smiles_len = config.max_smiles_len
    
    for i in tqdm(range(len(dataset)), desc="Pre-tokenizing"):
        item = dataset[i]
        peaks = item["peaks"]
        
        
        # Truncate/pad peaks to max_peaks
       # actual_len = peaks.size(0)
       # slice_len = min(actual_len, max_peaks)
       # padded = torch.zeros(max_peaks, 2, dtype=torch.float32)  #  Fixed: torch.zeros() + dtype
       # padded[:slice_len, :] = peaks[:slice_len, :]
       # mask = torch.zeros(max_peaks, dtype=torch.bool)  #  Fixed: torch.zeros()
       # mask[:slice_len] = True
        
        # Tokenize SMILES once
        token_ids = tokenizer.encode(item["smiles"], max_length=max_smiles_len)
        
        all_peaks.append(peaks)
        all_tokens.append(token_ids)
        #all_tokens.append(token_ids)  #  Fixed: was appending peaks again
    
    cache_data = {
        "peaks": all_peaks,
        "tokens": torch.stack(all_tokens)
    }
    
    torch.save(cache_data, cache_path)
    print(f"Saved pre-tokenized cache to {cache_path}")
    return cache_data


def get_hpo_dataloaders(tokenizer, batch_size, max_peaks, subset_size=None, use_cache=True):
    """Creates DataLoaders using pre-tokenized cache for speed."""
    
    if use_cache:
        # Load pre-tokenized data
        cache_data = pre_tokenize_hpo_subset(tokenizer, subset_size)
        
        # Create a simple in-memory dataset
        class PreTokenizedDataset(torch.utils.data.Dataset):
            def __init__(self, cache):
                self.peaks = cache["peaks"]
                #self.masks = cache["masks"]
                self.tokens = cache["tokens"]
            
            def __len__(self):
                return len(self.peaks)
            
            def __getitem__(self, idx):
                return {
                    "peaks": self.peaks[idx],
                    "smiles_token": self.tokens[idx]
                }
        
        full_dataset = PreTokenizedDataset(cache_data)
    else:
        # Fallback to old slow method
        full_dataset = SpectralDataset(
            parquet_path=config.subset_data_path,
            is_test=False
        )
        # --- SMOKE BLOCK (data size controler) ---
        if subset_size is not None and subset_size < len(full_dataset):
            torch.manual_seed(42)
            indices = torch.randperm(len(full_dataset))[:subset_size].tolist()
            full_dataset = torch.utils.data.Subset(full_dataset, indices)
            print(f"*** SMOKE TEST: Using only {len(full_dataset)} samples ***")
    
    # Split
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(
        full_dataset, 
        [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # Simple collate (no tokenization needed!)
    def fast_collate(batch):
        padded_peaks = torch.zeros(len(batch), max_peaks, 2, dtype=torch.float32)
        masks = torch.zeros(len(batch), max_peaks, dtype=torch.bool)
        for i, item in enumerate(batch):
             # Truncate/pad peaks to max_peaks
                peaks = item["peaks"]
                actual_len = min(peaks.size(0), max_peaks)
                padded_peaks[i, :actual_len, :] = peaks[:actual_len, :]
                #masks = torch.zeros(max_peaks, dtype=torch.bool)  
                masks[i, :actual_len] = True
                
        return {
            "peaks": padded_peaks,
            "mask": masks,
            "smiles_token": torch.stack([b["smiles_token"] for b in batch])
        }
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=fast_collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size*2, shuffle=False, collate_fn=fast_collate, num_workers=0)
    
    return train_loader, val_loader
# -----------------------------------------------------------------------------------

"""  
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    # Pull max_smiles_len from config.yaml
    max_smiles_len = config.max_smiles_len #['max_smiles_len'] 
    collate_fn = SpectralCollate(tokenizer=tokenizer, max_peaks=max_peaks, max_smiles_len=max_smiles_len)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size*2, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    return train_loader, val_loader
"""