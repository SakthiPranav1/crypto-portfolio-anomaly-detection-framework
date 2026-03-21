""" 
Phase 3: Model Training Execution (PyTorch Version)
Trains the TCN (Temporal Convolutional Network) using PyTorch with efficient data loading.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from tqdm import tqdm

from config import (
    ASSETS, BATCH_SIZE, SEQUENCE_LENGTH, NUM_FEATURES, 
    TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO,
    DATA_DIR, FEATURE_COLUMNS, ENGINEERED_FEATURES, INPUT_FEATURES
)
from model import NHiTS, CryptoTCN, CryptoLSTM

# ============================================================================
# CUSTOM LOSS FUNCTION WITH DIRECTIONAL PENALTY
# ============================================================================

class DirectionalMSELoss(nn.Module):
    """
    Custom loss that combines MSE with directional accuracy penalty.
    Also penalizes low variance (to prevent mean collapse).
    """
    def __init__(self, direction_weight=0.1, variance_weight=0.1):
        super(DirectionalMSELoss, self).__init__()
        self.mse = nn.MSELoss()
        self.direction_weight = direction_weight
        self.variance_weight = variance_weight
    
    def forward(self, predictions, targets):
        # Standard MSE loss
        mse_loss = self.mse(predictions, targets)
        
        # Directional penalty: penalize when signs differ
        pred_sign = torch.sign(predictions)
        target_sign = torch.sign(targets)
        direction_mismatch = (pred_sign != target_sign).float()
        direction_penalty = direction_mismatch.mean()
        
        # Variance penalty: encourage predictions to have similar variance as targets
        # This prevents collapse to mean (predicting 0 for everything)
        pred_var = predictions.var()
        target_var = targets.var()
        variance_penalty = torch.abs(pred_var - target_var) / (target_var + 1e-8)
        
        # Combine losses
        total_loss = mse_loss + self.direction_weight * direction_penalty + self.variance_weight * variance_penalty
        
        return total_loss

# ============================================================================
# CUSTOM DATASET
# ============================================================================

class CryptoDataset(Dataset):
    def __init__(self, data, sequence_length=60):
        """
        Custom Dataset for Crypto Data.
        
        Args:
            data (np.ndarray): Array of shape (num_samples, num_features)
            sequence_length (int): Length of input sequences
        """
        self.data = torch.FloatTensor(data)
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.data) - self.sequence_length
    
    def __getitem__(self, idx):
        # Input sequence: data[idx : idx+seq_len]
        x = self.data[idx : idx + self.sequence_length]
        
        # Target: log_return of the NEXT step (idx + seq_len)
        # Assuming log_return is the first column (index 0) based on config.INPUT_FEATURES
        y = self.data[idx + self.sequence_length, 0]
        
        return x, y

# ============================================================================
# DATA LOADING UTILS
# ============================================================================

def load_and_preprocess_data(asset):
    """
    Load data for a specific asset and prepare it for training.
    Re-implements basic feature engineering on-the-fly to avoid complex TFRecord parsing.
    """
    print(f"Loading data for {asset}...")
    file_path = os.path.join(DATA_DIR, f"{asset}.parquet")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_parquet(file_path)
    
    # --- Quick Feature Engineering (Matching Phase 1 Logic) ---
    # 1. Log Return
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 2. Volatility
    df['volatility'] = (df['high'] - df['low']) / df['close']
    
    # 3. Volume Change
    df['volume_change'] = np.log(df['volume'] / df['volume'].shift(1).replace(0, 1))
    
    # 4. High-Low Range
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    
    # 5. Normalized OHLC (vs previous close)
    prev_close = df['close'].shift(1)
    df['open_norm'] = (df['open'] - prev_close) / prev_close
    df['high_norm'] = (df['high'] - prev_close) / prev_close
    df['low_norm'] = (df['low'] - prev_close) / prev_close
    df['close_norm'] = (df['close'] - prev_close) / prev_close
    
    # 6. Volume Norm (Z-score 20-period)
    rolling_mean = df['volume'].rolling(window=20).mean()
    rolling_std = df['volume'].rolling(window=20).std()
    df['volume_norm'] = (df['volume'] - rolling_mean) / rolling_std.replace(0, 1)
    
    # Clean up NaNs
    df.dropna(inplace=True)
    
    # Select feature columns in correct order
    features = INPUT_FEATURES
    
    # Filter for infinity
    df = df.replace([np.inf, -np.inf], 0)
    
    # Convert to numpy
    data_matrix = df[features].values.astype(np.float32)
    
    return data_matrix

def create_dataloaders(data_matrix, batch_size=BATCH_SIZE):
    """Split data and create PyTorch DataLoaders."""
    total_len = len(data_matrix)
    train_size = int(total_len * TRAIN_RATIO)
    val_size = int(total_len * VALIDATION_RATIO)
    
    train_data = data_matrix[:train_size]
    val_data = data_matrix[train_size : train_size+val_size]
    test_data = data_matrix[train_size+val_size:]
    
    train_dataset = CryptoDataset(train_data, SEQUENCE_LENGTH)
    val_dataset = CryptoDataset(val_data, SEQUENCE_LENGTH)
    test_dataset = CryptoDataset(test_data, SEQUENCE_LENGTH)
    
    # Create DataLoaders
    # Using pin_memory=True for faster transfer to GPU
    # num_workers=0 avoids Windows multiprocessing issues, increase if stable
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    
    return train_loader, val_loader, test_loader

# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_model(asset, epochs=30, dry_run=False, output_dir="models"):
    """
    Train model for a single asset using PyTorch.
    """
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n" + "="*50)
    print(f"TRAINING: {asset}")
    print(f"DEVICE: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*50)
    
    # 2. Prepare Data
    try:
        data_matrix = load_and_preprocess_data(asset)
        train_loader, val_loader, test_loader = create_dataloaders(data_matrix)
    except Exception as e:
        print(f"Error loading data for {asset}: {e}")
        return
    
    if dry_run:
        print("DRY RUN: Limiting execution...")
        epochs = 1
        # Truncate dataset logic would happen here, but for simplicity we just run 1 epoch
    
    # 3. Model Setup - Using N-HiTS (best for multi-scale temporal patterns)
    model = NHiTS(
        input_size=NUM_FEATURES,
        seq_length=SEQUENCE_LENGTH,
        hidden_size=256,
        n_stacks=3,
        n_blocks_per_stack=2,
        dropout=0.1
    ).to(device)
    
    print(f"Model: N-HiTS with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Custom loss with directional penalty + variance penalty (prevents mean collapse)
    criterion = DirectionalMSELoss(direction_weight=0.1, variance_weight=0.1)
    
    # Optimizer with L2 regularization (weight_decay)
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    
    # Cosine annealing with warm restarts - better for TCN
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6
    )
    
    # Gradient clipping value
    max_grad_norm = 1.0
    
    # 4. Training Loop
    best_val_loss = float('inf')
    patience = 7  # Increased patience
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        # Progress bar
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
        
        for batch_x, batch_y in loop:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            # Forward
            predictions = model(batch_x)
            # Flatten predictions and targets to match shapes (batch_size, 1) -> (batch_size) or vice versa
            loss = criterion(predictions.squeeze(), batch_y)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            train_loss += loss.item()
            
            # Update output only occasionally to speed up
            if dry_run and loop.n > 10: break # Quick exit for dry run
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                predictions = model(batch_x)
                loss = criterion(predictions.squeeze(), batch_y)
                val_loss += loss.item()
                if dry_run: break
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        # Calculate directional accuracy on validation
        model.eval()
        correct_dir = 0
        total_samples = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x).squeeze()
                correct_dir += ((torch.sign(preds) == torch.sign(batch_y)).sum().item())
                total_samples += batch_y.size(0)
        dir_accuracy = 100 * correct_dir / total_samples if total_samples > 0 else 0
        
        # Print epoch summary
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1}: train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}, dir_acc={dir_accuracy:.1f}%, lr={current_lr:.6f}")
        
        # Step the scheduler
        scheduler.step()
        
        # Checkpoint & Early Stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save best model
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f"nhits_{asset}_best.pth")
            torch.save(model.state_dict(), save_path)
            if not dry_run:
                print(f"  Saved best model to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    # 5. Final Evaluation
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            predictions = model(batch_x)
            loss = criterion(predictions.squeeze(), batch_y)
            test_loss += loss.item()
            if dry_run: break
            
    avg_test_loss = test_loss / len(test_loader)
    print(f"\nFinal Test Loss (MSE): {avg_test_loss:.6f}")
    print(f"Completed {asset}.")


def main():
    parser = argparse.ArgumentParser(description="Train Crypto LSTM Model (PyTorch)")
    parser.add_argument("--asset", type=str, help="Train on specific asset (e.g., BTC-USDT) or 'ALL'")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--dry-run", action="store_true", help="Run quick test")
    
    args = parser.parse_args()
    
    if args.asset == "ALL":
        for asset in ASSETS:
            train_model(asset, args.epochs, args.dry_run)
    elif args.asset:
        train_model(args.asset, args.epochs, args.dry_run)
    else:
        print("Please specify --asset (e.g., BTC-USDT or ALL)")

if __name__ == "__main__":
    main()
