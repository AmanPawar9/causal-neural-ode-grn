import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from typing import Dict, Any
from src.model import NeuralODE, ODEFunc

def train_model(
    model: NeuralODE,
    expression_data: torch.Tensor,
    time_points: torch.Tensor,
    config: Dict[str, Any]) -> None:
    """
    Trains the Neural ODE model.

    Args:
        model (NeuralODE): The Neural ODE model instance.
        expression_data (torch.Tensor): Ground truth time-series data.
        time_points (torch.Tensor): Time points for the data.
        config (Dict[str, Any]): A dictionary of training hyperparameters.
            Expected keys: 'lr', 'epochs', 'l1_lambda'.
    """
    # --- Configuration ---
    learning_rate = config.get('lr', 1e-3)
    num_epochs = config.get('epochs', 500)
    l1_lambda = config.get('l1_lambda', 0.01)

    # --- Setup ---
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # Mean Squared Error for trajectory reconstruction
    reconstruction_loss_fn = nn.MSELoss()
    
    # The initial condition is the gene expression at the first time point
    x0 = expression_data[0] # Shape: [1, num_genes]

    print("--- Starting Model Training ---")
    
    # --- Training Loop ---
    for epoch in tqdm(range(num_epochs), desc="Training Progress"):
        optimizer.zero_grad()
        
        # Get the model's prediction for the entire trajectory
        predicted_trajectory = model(x0, time_points)
        
        # 1. Reconstruction Loss: How well the prediction matches the true data
        reconstruction_loss = reconstruction_loss_fn(predicted_trajectory, expression_data)
        
        # 2. L1 Sparsity Loss: Encourages the network weights to be zero
        # This is the key to learning a sparse, interpretable GRN
        # Apply L1 regularization to all linear layers
        l1_norm = 0
        for module in model.ode_func.net.modules():
            if isinstance(module, nn.Linear):
                l1_norm += module.weight.abs().sum()
        sparsity_loss = l1_lambda * l1_norm
        
        # 3. Total Loss
        total_loss = reconstruction_loss + sparsity_loss
        
        total_loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch [{epoch+1}/{num_epochs}], "
                f"Total Loss: {total_loss.item():.6f}, "
                f"Reconstruction Loss: {reconstruction_loss.item():.6f}, "
                f"Sparsity Loss: {sparsity_loss.item():.6f}"
            )

    print("--- Training Finished ---")