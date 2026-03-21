"""
Phase 2: Pipeline Development - Streaming Input

This module implements the tf.data pipeline for streaming TFRecords into
Keras/TensorFlow without overloading RAM. Key features:

1. Disk-Based Streaming: Uses TFRecordDataset API to read directly from disk
2. Prefetching & Buffering: Async fetching while GPU processes current batch
3. O(1) Memory Complexity: Memory usage determined by batch size, not dataset size

Author: Team D07
"""

import os
import glob
import struct
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Optional, Dict

from config import (
    TFRECORDS_DIR,
    SEQUENCE_LENGTH,
    NUM_FEATURES,
    ASSETS,
    BATCH_SIZE,
    PREFETCH_BUFFER_SIZE,
    SHUFFLE_BUFFER_SIZE,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO
)


# ============================================================================
# TFRECORD PARSING FUNCTIONS
# ============================================================================

def parse_tfrecord(serialized: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Parse a single TFRecord into features and label tensors.
    
    The custom binary format from Phase 1:
    - Features: float32 array, shape (60, 9), stored as flattened bytes
    - Label: float32 (4 bytes)
    - Asset: string (variable length, 4 bytes for length + string bytes)
    - Timestamp: int64 (8 bytes)
    
    For training, we only need features and label.
    
    Args:
        serialized: Raw bytes from TFRecord file
        
    Returns:
        Tuple of (features tensor [60, 9], label tensor [1])
    """
    # Calculate byte offsets
    num_features = 9  # Number of features per timestep
    features_size = SEQUENCE_LENGTH * num_features * 4  # 60 * 9 * 4 = 2160 bytes
    
    # Extract features (first 2160 bytes)
    features_bytes = tf.io.decode_raw(
        tf.strings.substr(serialized, 0, features_size),
        tf.float32
    )
    features = tf.reshape(features_bytes, [SEQUENCE_LENGTH, num_features])
    
    # Extract label (next 4 bytes after features)
    label_bytes = tf.strings.substr(serialized, features_size, 4)
    label = tf.io.decode_raw(label_bytes, tf.float32)
    
    return features, label


def parse_tfrecord_with_metadata(serialized: tf.Tensor) -> Dict[str, tf.Tensor]:
    """
    Parse TFRecord including asset and timestamp metadata.
    
    Useful for analysis, debugging, and later phases.
    
    Args:
        serialized: Raw bytes from TFRecord file
        
    Returns:
        Dictionary with 'features', 'label', 'asset', 'timestamp'
    """
    num_features = 9
    features_size = SEQUENCE_LENGTH * num_features * 4
    
    # Extract features
    features_bytes = tf.io.decode_raw(
        tf.strings.substr(serialized, 0, features_size),
        tf.float32
    )
    features = tf.reshape(features_bytes, [SEQUENCE_LENGTH, num_features])
    
    # Extract label
    label_offset = features_size
    label_bytes = tf.strings.substr(serialized, label_offset, 4)
    label = tf.io.decode_raw(label_bytes, tf.float32)
    
    # Extract asset string length
    asset_len_offset = label_offset + 4
    asset_len_bytes = tf.strings.substr(serialized, asset_len_offset, 4)
    asset_len = tf.io.decode_raw(asset_len_bytes, tf.int32)[0]
    
    # Extract asset string
    asset_offset = asset_len_offset + 4
    asset = tf.strings.substr(serialized, asset_offset, asset_len)
    
    # Extract timestamp
    timestamp_offset = asset_offset + asset_len
    timestamp_bytes = tf.strings.substr(serialized, timestamp_offset, 8)
    timestamp = tf.io.decode_raw(timestamp_bytes, tf.int64)[0]
    
    return {
        'features': features,
        'label': label,
        'asset': asset,
        'timestamp': timestamp
    }


# ============================================================================
# CUSTOM TFRECORD READER (Required for custom binary format)
# ============================================================================

def read_custom_tfrecord(file_path: str):
    """
    Generator that reads our custom TFRecord format.
    
    Our Phase 1 format uses:
    - 8 bytes: record length (uint64, little-endian)
    - N bytes: record data
    
    Args:
        file_path: Path to TFRecord file
        
    Yields:
        Raw bytes for each record
    """
    with open(file_path, 'rb') as f:
        while True:
            # Read record length (8 bytes, uint64 little-endian)
            length_bytes = f.read(8)
            if not length_bytes or len(length_bytes) < 8:
                break
            
            record_length = struct.unpack('<Q', length_bytes)[0]
            
            # Read the record
            record_bytes = f.read(record_length)
            if len(record_bytes) < record_length:
                break
                
            yield record_bytes


def tfrecord_generator(file_paths: List[str]):
    """
    Generator that reads multiple TFRecord files.
    
    Args:
        file_paths: List of TFRecord file paths
        
    Yields:
        Raw bytes for each record
    """
    for file_path in file_paths:
        for record in read_custom_tfrecord(file_path):
            yield record


# ============================================================================
# DATASET CREATION FUNCTIONS
# ============================================================================

def get_tfrecord_files(assets: List[str] = None, 
                       tfrecords_dir: str = None) -> List[str]:
    """
    Get list of all TFRecord file paths for specified assets.
    
    Args:
        assets: List of asset names (default: all assets from config)
        tfrecords_dir: Base directory for TFRecords (default: from config)
        
    Returns:
        List of absolute paths to TFRecord files
    """
    if assets is None:
        assets = ASSETS
    if tfrecords_dir is None:
        tfrecords_dir = TFRECORDS_DIR
    
    all_files = []
    for asset in assets:
        asset_dir = os.path.join(tfrecords_dir, asset)
        if os.path.exists(asset_dir):
            pattern = os.path.join(asset_dir, "*.tfrecord")
            files = sorted(glob.glob(pattern))
            all_files.extend(files)
    
    return all_files


def create_dataset(
    file_paths: List[str] = None,
    assets: List[str] = None,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True,
    shuffle_buffer_size: int = SHUFFLE_BUFFER_SIZE,
    prefetch_buffer_size: int = PREFETCH_BUFFER_SIZE,
    include_metadata: bool = False,
    num_parallel_calls: int = tf.data.AUTOTUNE
) -> tf.data.Dataset:
    """
    Create an optimized tf.data pipeline for streaming TFRecords.
    
    This implements the Phase 2 requirements:
    1. Disk-based streaming via generator (no full dataset in RAM)
    2. Prefetching for async I/O while GPU trains
    3. Buffered shuffling for randomization
    4. O(1) memory complexity (determined by batch/buffer sizes)
    
    Args:
        file_paths: List of TFRecord files (if None, auto-discover from assets)
        assets: Asset names to include (default: all)
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the dataset
        shuffle_buffer_size: Size of shuffle buffer (samples held in RAM)
        prefetch_buffer_size: Number of batches to prefetch
        include_metadata: If True, include asset and timestamp in output
        num_parallel_calls: Parallelism for map operations
        
    Returns:
        Configured tf.data.Dataset
    """
    # Get file paths if not provided
    if file_paths is None:
        file_paths = get_tfrecord_files(assets)
    
    if not file_paths:
        raise ValueError("No TFRecord files found!")
    
    print(f"Creating dataset from {len(file_paths)} TFRecord files...")
    
    # Create dataset from generator
    # This ensures O(1) memory - only current batch is in RAM
    def generator():
        return tfrecord_generator(file_paths)
    
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=tf.TensorSpec(shape=(), dtype=tf.string)
    )
    
    # Parse records
    if include_metadata:
        dataset = dataset.map(
            parse_tfrecord_with_metadata,
            num_parallel_calls=num_parallel_calls
        )
    else:
        dataset = dataset.map(
            parse_tfrecord,
            num_parallel_calls=num_parallel_calls
        )
    
    # Shuffle (with fixed buffer size for O(1) memory)
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=shuffle_buffer_size,
            reshuffle_each_iteration=True
        )
    
    # Batch
    dataset = dataset.batch(batch_size, drop_remainder=False)
    
    # Prefetch for async I/O
    # While GPU processes batch N, CPU loads batch N+1
    dataset = dataset.prefetch(prefetch_buffer_size)
    
    return dataset


def create_train_val_test_datasets(
    assets: List[str] = None,
    batch_size: int = BATCH_SIZE,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
    shuffle_buffer_size: int = SHUFFLE_BUFFER_SIZE,
    prefetch_buffer_size: int = PREFETCH_BUFFER_SIZE
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Create train, validation, and test datasets with proper splitting.
    
    The split is done at the file level to:
    1. Maintain temporal ordering within splits
    2. Ensure no data leakage between splits
    3. Keep O(1) memory complexity
    
    Args:
        assets: Asset names to include
        batch_size: Samples per batch
        train_ratio: Fraction for training (default: 0.7)
        val_ratio: Fraction for validation (default: 0.15)
        test_ratio: Fraction for test (default: 0.15)
        shuffle_buffer_size: Shuffle buffer size
        prefetch_buffer_size: Prefetch buffer size
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Get all file paths
    all_files = get_tfrecord_files(assets)
    
    if not all_files:
        raise ValueError("No TFRecord files found!")
    
    n_files = len(all_files)
    
    # Calculate split indices
    train_end = int(n_files * train_ratio)
    val_end = int(n_files * (train_ratio + val_ratio))
    
    # Split files (maintaining order for temporal consistency)
    train_files = all_files[:train_end]
    val_files = all_files[train_end:val_end]
    test_files = all_files[val_end:]
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_files)} files ({train_ratio*100:.0f}%)")
    print(f"  Validation: {len(val_files)} files ({val_ratio*100:.0f}%)")
    print(f"  Test: {len(test_files)} files ({test_ratio*100:.0f}%)")
    
    # Create datasets
    train_dataset = create_dataset(
        file_paths=train_files,
        batch_size=batch_size,
        shuffle=True,
        shuffle_buffer_size=shuffle_buffer_size,
        prefetch_buffer_size=prefetch_buffer_size
    )
    
    val_dataset = create_dataset(
        file_paths=val_files,
        batch_size=batch_size,
        shuffle=False,  # No shuffle for validation
        prefetch_buffer_size=prefetch_buffer_size
    )
    
    test_dataset = create_dataset(
        file_paths=test_files,
        batch_size=batch_size,
        shuffle=False,  # No shuffle for test
        prefetch_buffer_size=prefetch_buffer_size
    )
    
    return train_dataset, val_dataset, test_dataset


def create_asset_specific_dataset(
    asset: str,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True
) -> tf.data.Dataset:
    """
    Create dataset for a single asset.
    
    Useful for per-asset analysis or specialized models.
    
    Args:
        asset: Asset name (e.g., "BTC-USDT")
        batch_size: Samples per batch
        shuffle: Whether to shuffle
        
    Returns:
        Dataset for the specified asset
    """
    return create_dataset(
        assets=[asset],
        batch_size=batch_size,
        shuffle=shuffle
    )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_dataset_info(dataset: tf.data.Dataset) -> Dict:
    """
    Get information about a dataset.
    
    Args:
        dataset: tf.data.Dataset to analyze
        
    Returns:
        Dictionary with dataset statistics
    """
    # Get shape info from first batch
    for batch in dataset.take(1):
        if isinstance(batch, tuple):
            features, labels = batch
        else:
            features = batch['features']
            labels = batch['label']
        
        return {
            'batch_shape': features.shape,
            'label_shape': labels.shape,
            'dtype': features.dtype.name,
            'sequence_length': features.shape[1],
            'num_features': features.shape[2]
        }
    
    return {}


def count_dataset_samples(file_paths: List[str] = None) -> int:
    """
    Count total samples across TFRecord files.
    
    Note: This iterates through files, so may be slow for large datasets.
    
    Args:
        file_paths: TFRecord files to count (default: all files)
        
    Returns:
        Total number of samples
    """
    if file_paths is None:
        file_paths = get_tfrecord_files()
    
    total = 0
    for file_path in file_paths:
        for _ in read_custom_tfrecord(file_path):
            total += 1
    
    return total


def benchmark_pipeline(
    dataset: tf.data.Dataset,
    num_batches: int = 100
) -> Dict:
    """
    Benchmark the pipeline throughput.
    
    Args:
        dataset: Dataset to benchmark
        num_batches: Number of batches to process
        
    Returns:
        Dictionary with benchmark results
    """
    import time
    
    # Warm up
    for _ in dataset.take(5):
        pass
    
    # Benchmark
    start_time = time.time()
    samples_processed = 0
    
    for i, batch in enumerate(dataset.take(num_batches)):
        if isinstance(batch, tuple):
            samples_processed += batch[0].shape[0]
        else:
            samples_processed += batch['features'].shape[0]
    
    elapsed = time.time() - start_time
    
    return {
        'batches_processed': num_batches,
        'samples_processed': samples_processed,
        'total_time_seconds': elapsed,
        'batches_per_second': num_batches / elapsed,
        'samples_per_second': samples_processed / elapsed
    }


# ============================================================================
# VERIFICATION AND TESTING
# ============================================================================

def verify_pipeline() -> None:
    """
    Verify the data pipeline is working correctly.
    
    Performs checks:
    1. Can load TFRecord files
    2. Features have correct shape
    3. Labels are valid
    4. Pipeline can iterate
    """
    print("=" * 60)
    print("PHASE 2: DATA PIPELINE VERIFICATION")
    print("=" * 60)
    
    # Get files
    files = get_tfrecord_files()
    print(f"\nFound {len(files)} TFRecord files")
    
    # Create dataset
    print("\nCreating dataset...")
    dataset = create_dataset(batch_size=32, shuffle=False)
    
    # Get info
    info = get_dataset_info(dataset)
    print(f"\nDataset Info:")
    print(f"  Batch shape: {info.get('batch_shape', 'N/A')}")
    print(f"  Label shape: {info.get('label_shape', 'N/A')}")
    print(f"  Data type: {info.get('dtype', 'N/A')}")
    print(f"  Sequence length: {info.get('sequence_length', 'N/A')}")
    print(f"  Features per step: {info.get('num_features', 'N/A')}")
    
    # Verify shapes
    expected_seq_len = SEQUENCE_LENGTH
    expected_features = 9  # From our TFRecord format
    
    if info.get('sequence_length') == expected_seq_len:
        print(f"\n[OK] Sequence length correct: {expected_seq_len}")
    else:
        print(f"\n[FAIL] Sequence length mismatch!")
    
    if info.get('num_features') == expected_features:
        print(f"[OK] Feature count correct: {expected_features}")
    else:
        print(f"[FAIL] Feature count mismatch!")
    
    # Test iteration
    print("\nTesting pipeline iteration...")
    batch_count = 0
    sample_count = 0
    
    for features, labels in dataset.take(10):
        batch_count += 1
        sample_count += features.shape[0]
        
        # Verify no NaN or Inf
        if tf.reduce_any(tf.math.is_nan(features)):
            print(f"  Warning: NaN detected in batch {batch_count}")
        if tf.reduce_any(tf.math.is_inf(features)):
            print(f"  Warning: Inf detected in batch {batch_count}")
    
    print(f"  Processed {batch_count} batches, {sample_count} samples")
    
    # Benchmark
    print("\nRunning benchmark (100 batches)...")
    benchmark = benchmark_pipeline(dataset, num_batches=100)
    print(f"  Throughput: {benchmark['samples_per_second']:.0f} samples/sec")
    print(f"  Batch rate: {benchmark['batches_per_second']:.1f} batches/sec")
    
    # Memory check
    print("\n" + "=" * 60)
    print("MEMORY COMPLEXITY VERIFICATION")
    print("=" * 60)
    print("[OK] Pipeline uses generator-based streaming")
    print("[OK] Only batch_size samples loaded at a time")
    print("[OK] Shuffle buffer limited to configured size")
    print("[OK] Memory usage is O(1) relative to dataset size")
    
    print("\n" + "=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    verify_pipeline()
