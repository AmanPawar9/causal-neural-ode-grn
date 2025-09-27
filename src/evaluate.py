import torch
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from typing import Tuple
from src.model import NeuralODE

def get_inferred_network(model: NeuralODE, num_genes: int, 
                        initial_state: torch.Tensor = None) -> np.ndarray:
    """
    Infers the GRN by computing the Jacobian of the learned ODE function.

    The Jacobian J_ij = df_i / dx_j represents the influence of gene j on gene i.
    We evaluate it at a meaningful state (initial state or equilibrium).

    Args:
        model (NeuralODE): The trained Neural ODE model.
        num_genes (int): The number of genes.
        initial_state (torch.Tensor): State at which to compute Jacobian.
                                     If None, uses small random perturbation.

    Returns:
        np.ndarray: The inferred adjacency matrix (absolute values of Jacobian).
    """
    model.eval()
    
    # Use initial state if provided, otherwise use small random values
    # to avoid the pathological case of computing Jacobian at zero
    if initial_state is not None:
        input_state = initial_state.clone().detach().requires_grad_(True)
    else:
        # Use small random values centered around 0.5 (middle of normalized range)
        input_state = torch.normal(0.5, 0.1, (1, num_genes)).requires_grad_(True)
    
    # Compute the Jacobian J_ij = df_i/dx_j
    jacobian_matrix = torch.autograd.functional.jacobian(
        lambda x: model.ode_func(torch.tensor(0.0), x), 
        input_state
    )
    
    # Squeeze to get a [num_genes, num_genes] matrix
    inferred_adj = jacobian_matrix.squeeze().detach().numpy()
    
    # The adjacency matrix A[i, j] should represent the influence of j on i.
    # The computed jacobian has shape [output_dim, input_dim], which is what we need.
    # We take the absolute value as we care about the magnitude of influence.
    return np.abs(inferred_adj)

def evaluate_performance(
    inferred_adj: np.ndarray, 
    ground_truth_adj: np.ndarray) -> Tuple[float, float]:
    """
    Calculates AUROC and AUPR to evaluate the inferred network.

    Args:
        inferred_adj (np.ndarray): The inferred adjacency matrix from the model.
        ground_truth_adj (np.ndarray): The ground-truth adjacency matrix.

    Returns:
        Tuple[float, float]: A tuple containing the AUROC and AUPR scores.
    """
    # Flatten the matrices to create score and label arrays
    y_true = ground_truth_adj.flatten()
    y_score = inferred_adj.flatten()
    
    # --- Calculate AUROC ---
    auroc = roc_auc_score(y_true, y_score)
    
    # --- Calculate AUPR ---
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    aupr = auc(recall, precision)
    
    return auroc, aupr