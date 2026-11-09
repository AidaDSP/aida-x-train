#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aida-x-train-ei: Test script to verify Edge Impulse compatibility
Creates dummy data to test the Edge Impulse compatibility

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import os
import numpy as np
import tempfile
import subprocess
import sys

def create_dummy_data(data_dir, seq_length=1000, n_samples=100, n_features=1):
    """Create dummy audio data for testing"""

    # Create training data - audio sequences
    X_train = np.random.randn(n_samples, seq_length, n_features).astype(np.float32)
    Y_train = np.random.randn(n_samples, seq_length, n_features).astype(np.float32) # Target audio

    # Create test data
    X_test = np.random.randn(20, seq_length, n_features).astype(np.float32)
    Y_test = np.random.randn(20, seq_length, n_features).astype(np.float32)

    # Save in Edge Impulse format
    np.save(os.path.join(data_dir, 'X_split_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'Y_split_train.npy'), Y_train)
    np.save(os.path.join(data_dir, 'X_split_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'Y_split_test.npy'), Y_test)

    print(f"Created dummy data:")
    print(f"  Training: {X_train.shape} -> {Y_train.shape}")
    print(f"  Test: {X_test.shape} -> {Y_test.shape}")

    return X_train.shape, Y_train.shape

if __name__ == "__main__":
    # Create temporary directories
    with tempfile.TemporaryDirectory() as temp_data_dir:
        with tempfile.TemporaryDirectory() as temp_out_dir:

            print("Setting up test environment...")

            # Create dummy data
            train_shape, target_shape = create_dummy_data(temp_data_dir)

            # Test the training script
            cmd = [
                sys.executable, 'train.py',
                '--data-directory', temp_data_dir,
                '--epochs', '2',
                '--learning-rate', '0.001',
                '--out-directory', temp_out_dir
            ]

            print(f"Running command: {' '.join(cmd)}")
            print("=" * 50)

            try:
                result = subprocess.run(cmd,
                                      capture_output=True,
                                      text=True,
                                      timeout=120) # 2 minute timeout

                print("STDOUT:")
                print(result.stdout)

                if result.stderr:
                    print("STDERR:")
                    print(result.stderr)

                if result.returncode == 0:
                    print("=" * 50)
                    print("✅ Test PASSED! Training script completed successfully.")

                    # Check if output files were created
                    expected_files = ['model.onnx', 'model_metadata.json', 'best_model.pth']
                    for file in expected_files:
                        file_path = os.path.join(temp_out_dir, file)
                        if os.path.exists(file_path):
                            print(f"✅ Output file created: {file}")
                        else:
                            print(f"❌ Missing output file: {file}")

                else:
                    print("=" * 50)
                    print(f"❌ Test FAILED! Return code: {result.returncode}")

            except subprocess.TimeoutExpired:
                print("❌ Test FAILED! Training took too long (timeout)")
            except Exception as e:
                print(f"❌ Test FAILED! Error: {e}")
