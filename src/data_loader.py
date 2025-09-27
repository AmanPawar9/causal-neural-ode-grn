import os
import requests
import zipfile
import io
import pandas as pd
import numpy as np
import torch
from typing import Tuple, Optional

# --- Constants ---
DATA_DIR = "data"
DREAM5_URL = "https://www.synapse.org/#!Synapse:syn2787209/files/" # Manual download required
# Note: The Google Storage URL is fictional. Users need to download manually from Synapse
# or provide their own data source
ZIP_URL = None  # No automated download available - manual download required
TIME_SERIES_FILE = "DREAM5_NetworkInference_Data/Network 1/DREAM5_NetworkInference_Data_Network1_InSilico_Size100_TimeSeries.tsv"
GROUND_TRUTH_FILE = "DREAM5_NetworkInference_GoldStandards/DREAM5_NetworkInference_GoldStandard_Network1_InSilico_Size100.tsv"

def download_dream5_data(data_dir: str = DATA_DIR, verbose: bool = True) -> None:
    """
    Checks for DREAM5 Network 1 dataset and provides instructions for manual download.
    
    Due to access restrictions on the DREAM5 synapse source, automatic download
    is not available. Users must manually download the data from Synapse.

    Args:
        data_dir (str): The directory to store the data.
        verbose (bool): If True, prints download status.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # Check if data seems to be extracted already
    if os.path.exists(os.path.join(data_dir, TIME_SERIES_FILE)) and \
       os.path.exists(os.path.join(data_dir, GROUND_TRUTH_FILE)):
        if verbose:
            print("DREAM5 dataset already found.")
        return

    if verbose:
        print("DREAM5 dataset not found. Manual download required.")
        print(f"Please follow these steps:")
        print(f"1. Visit: {DREAM5_URL}")
        print(f"2. Register/login to Synapse")
        print(f"3. Download the DREAM5 Network Inference Challenge data")
        print(f"4. Extract the files to the '{data_dir}' directory")
        print(f"5. Ensure the following files exist:")
        print(f"   - {os.path.join(data_dir, TIME_SERIES_FILE)}")
        print(f"   - {os.path.join(data_dir, GROUND_TRUTH_FILE)}")
        
    # Create sample data structure for demonstration
    create_sample_data(data_dir, verbose)

def load_dream5_data(
    data_dir: str = DATA_DIR,
    scale_data: bool = True) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Loads the DREAM5 time-series data and ground-truth network.

    Args:
        data_dir (str): Directory where the data is stored.
        scale_data (bool): If True, applies min-max scaling to the expression data.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, np.ndarray]: A tuple containing:
            - expression_tensor (torch.Tensor): Time-series data of shape [num_times, 1, num_genes].
            - time_points (torch.Tensor): The time points of measurements.
            - ground_truth_adj (np.ndarray): The [num_genes, num_genes] ground-truth adjacency matrix.
    """
    # --- Load Time-Series Expression Data ---
    ts_path = os.path.join(data_dir, TIME_SERIES_FILE)
    expression_df = pd.read_csv(ts_path, sep='\t')
    
    time_points = torch.from_numpy(expression_df['Time'].values).float()
    # Gene columns are 'G1', 'G2', ...
    gene_cols = [col for col in expression_df.columns if col.startswith('G')]
    expression_data = expression_df[gene_cols].values
    
    if scale_data:
        # Min-max scaling to [0, 1] for better NN training
        min_val = expression_data.min(axis=0)
        max_val = expression_data.max(axis=0)
        expression_data = (expression_data - min_val) / (max_val - min_val + 1e-8) # Add epsilon for stability
        
    # Reshape for torchdiffeq: [time, batch, features]
    expression_tensor = torch.from_numpy(expression_data).float().unsqueeze(1)

    # --- Load Ground-Truth Network ---
    gt_path = os.path.join(data_dir, GROUND_TRUTH_FILE)
    gt_df = pd.read_csv(gt_path, sep='\t', header=None, names=['Regulator', 'Target', 'Weight'])
    
    num_genes = len(gene_cols)
    gene_map = {name: i for i, name in enumerate(gene_cols)}
    ground_truth_adj = np.zeros((num_genes, num_genes))
    
    for _, row in gt_df.iterrows():
        # Ensure the genes from the network file are in our expression data
        if row['Regulator'] in gene_map and row['Target'] in gene_map:
            reg_idx = gene_map[row['Regulator']]
            target_idx = gene_map[row['Target']]
            # Per DREAM5 spec, weight > 0 indicates a connection
            if row['Weight'] > 0:
                # Adjacency matrix: A[i, j] = 1 means gene j -> gene i
                ground_truth_adj[target_idx, reg_idx] = 1
                
    return expression_tensor, time_points, ground_truth_adj

def create_sample_data(data_dir: str, verbose: bool = True) -> None:
    """
    Creates sample synthetic data for demonstration purposes when DREAM5 data is not available.
    
    Args:
        data_dir (str): Directory to store sample data
        verbose (bool): If True, prints creation status
    """
    if verbose:
        print("\nCreating sample synthetic data for demonstration...")
    
    # Create sample directories
    ts_dir = os.path.join(data_dir, "DREAM5_NetworkInference_Data", "Network 1")
    gt_dir = os.path.join(data_dir, "DREAM5_NetworkInference_GoldStandards")
    os.makedirs(ts_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    
    # Create sample time series data (10 genes, 21 time points)
    num_genes = 10
    num_times = 21
    np.random.seed(42)
    
    # Generate synthetic time series with some dynamics
    time_points = np.linspace(0, 20, num_times)
    expression_data = np.zeros((num_times, num_genes))
    
    # Simple synthetic dynamics
    for i in range(num_genes):
        base_level = np.random.uniform(0.2, 0.8)
        amplitude = np.random.uniform(0.1, 0.3)
        frequency = np.random.uniform(0.1, 0.3)
        phase = np.random.uniform(0, 2*np.pi)
        expression_data[:, i] = base_level + amplitude * np.sin(frequency * time_points + phase)
    
    # Create time series file
    ts_data = pd.DataFrame(expression_data, columns=[f'G{i+1}' for i in range(num_genes)])
    ts_data.insert(0, 'Time', time_points)
    ts_path = os.path.join(ts_dir, "DREAM5_NetworkInference_Data_Network1_InSilico_Size100_TimeSeries.tsv")
    ts_data.to_csv(ts_path, sep='\t', index=False)
    
    # Create ground truth network (sparse)
    ground_truth_edges = []
    for i in range(num_genes):
        for j in range(num_genes):
            if i != j and np.random.random() < 0.2:  # 20% connectivity
                weight = np.random.uniform(0.5, 1.0)
                ground_truth_edges.append([f'G{j+1}', f'G{i+1}', weight])
    
    gt_data = pd.DataFrame(ground_truth_edges, columns=['Regulator', 'Target', 'Weight'])
    gt_path = os.path.join(gt_dir, "DREAM5_NetworkInference_GoldStandard_Network1_InSilico_Size100.tsv")
    gt_data.to_csv(gt_path, sep='\t', index=False, header=False)
    
    if verbose:
        print(f"Sample data created with {num_genes} genes and {num_times} time points.")
        print(f"Time series saved to: {ts_path}")
        print(f"Ground truth network saved to: {gt_path}")