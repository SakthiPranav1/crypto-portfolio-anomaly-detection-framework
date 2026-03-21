"""
Configuration settings for the Crypto Portfolio Management Pipeline.

This module contains all configuration constants including:
- File paths for data and outputs
- Sequence length for LSTM input
- Asset symbols list
- Spark configuration settings
"""

import os

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

# Base project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
TFRECORDS_DIR = os.path.join(BASE_DIR, "tfrecords")

# ============================================================================
# ASSET CONFIGURATION
# ============================================================================

# Target USDT trading pairs
ASSETS = ["BTC-USDT", "ETH-USDT", "BNB-USDT", "ADA-USDT", "SOL-USDT"]

# Parquet file paths
PARQUET_FILES = {
    asset: os.path.join(DATA_DIR, f"{asset}.parquet") for asset in ASSETS
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Sequence length for LSTM input (60 time steps)
SEQUENCE_LENGTH = 60

# Feature columns from Parquet files
FEATURE_COLUMNS = [
    "open",
    "high", 
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades"
]

# Engineered features that will be added
ENGINEERED_FEATURES = [
    "log_return",
    "volatility",
    "volume_change",
    "high_low_range"
]

# Features that are actually included in the final tensor (9 features)
# This MUST match the feature_cols list in batch_processor.py -> create_sequences_and_save_tfrecords
INPUT_FEATURES = [
    "log_return", 
    "volatility", 
    "volume_change", 
    "high_low_range",
    "open_norm", 
    "high_norm", 
    "low_norm", 
    "close_norm", 
    "volume_norm"
]

# Total number of input features for the model
NUM_FEATURES = len(INPUT_FEATURES)

# ============================================================================
# SPARK CONFIGURATION
# ============================================================================

SPARK_CONFIG = {
    "app_name": "CryptoPortfolioBatchProcessor",
    "master": "local[*]",  # Use all available cores
    "driver_memory": "4g",
    "executor_memory": "4g",
    "shuffle_partitions": "200",
    "memory_fraction": "0.6",
    "memory_storage_fraction": "0.5"
}

# ============================================================================
# HDFS CONFIGURATION
# ============================================================================

# HDFS Mode: Set to True for distributed HDFS, False for local filesystem simulation
# When USE_HDFS is False, we use Spark's file:// protocol to simulate HDFS behavior
USE_HDFS = False

# HDFS Settings (used when USE_HDFS is True)
HDFS_CONFIG = {
    "namenode": "hdfs://localhost:9000",  # HDFS NameNode address
    "user": "hadoop",                      # HDFS user
    "replication": 1,                      # Replication factor (1 for local, 3 for production)
}

# HDFS-style paths (works with both HDFS and local filesystem via Spark)
# When USE_HDFS is False, these use file:// protocol for HDFS-compatible local storage
def get_hdfs_path(local_path: str) -> str:
    """
    Convert local path to HDFS-compatible path.
    
    In HDFS mode: Returns hdfs://namenode/path
    In Local mode: Returns file:///absolute/path (HDFS-compatible local)
    
    This allows the same code to work with both local and HDFS storage.
    """
    if USE_HDFS:
        # Convert to HDFS path
        relative = os.path.relpath(local_path, BASE_DIR)
        return f"{HDFS_CONFIG['namenode']}/crypto_portfolio/{relative}"
    else:
        # Use file:// protocol for HDFS-compatible local storage
        # This makes Spark treat local filesystem like HDFS
        abs_path = os.path.abspath(local_path)
        # Convert Windows path to URI format
        return "file:///" + abs_path.replace("\\", "/")

# HDFS-compatible paths for Spark operations
HDFS_DATA_DIR = get_hdfs_path(DATA_DIR)
HDFS_TFRECORDS_DIR = get_hdfs_path(TFRECORDS_DIR)
HDFS_PROCESSED_DIR = get_hdfs_path(PROCESSED_DIR)

# ============================================================================
# TFRECORD CONFIGURATION
# ============================================================================

# Number of records per TFRecord file (for sharding/distributed storage)
RECORDS_PER_FILE = 50000

# Compression type for TFRecords
TFRECORD_COMPRESSION = "GZIP"

# ============================================================================
# DATA CLEANING CONFIGURATION
# ============================================================================

# Maximum allowed gap in minutes before forward-fill
MAX_GAP_MINUTES = 60

# Minimum valid price threshold
MIN_PRICE_THRESHOLD = 0.0

# ============================================================================
# TRAINING CONFIGURATION (for later phases)
# ============================================================================

BATCH_SIZE = 256
PREFETCH_BUFFER_SIZE = 1024
SHUFFLE_BUFFER_SIZE = 10000

# Train/Validation/Test split ratios
TRAIN_RATIO = 0.7
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def ensure_directories():
    """Create necessary directories if they don't exist."""
    for directory in [DATA_DIR, PROCESSED_DIR, TFRECORDS_DIR]:
        os.makedirs(directory, exist_ok=True)


if __name__ == "__main__":
    # Print configuration for debugging
    print("=" * 60)
    print("PROJECT CONFIGURATION")
    print("=" * 60)
    print(f"Base Directory: {BASE_DIR}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"TFRecords Directory: {TFRECORDS_DIR}")
    print(f"\nAssets: {', '.join(ASSETS)}")
    print(f"Sequence Length: {SEQUENCE_LENGTH}")
    print(f"Number of Features: {NUM_FEATURES}")
    print()
    print("=" * 60)
    print("HDFS CONFIGURATION")
    print("=" * 60)
    print(f"HDFS Mode: {'Enabled (Distributed)' if USE_HDFS else 'Simulated (Local file://)'}")
    print(f"HDFS NameNode: {HDFS_CONFIG['namenode']}")
    print(f"HDFS Data Path: {HDFS_DATA_DIR}")
    print(f"HDFS TFRecords Path: {HDFS_TFRECORDS_DIR}")
    print("=" * 60)

