import torch
import torch.nn as nn
from torchdiffeq import odeint

class ODEFunc(nn.Module):
    """
    Represents the function f in the ODE dx/dt = f(t, x, \theta).
    This is implemented as a simple Multi-Layer Perceptron (MLP).
    """
    def __init__(self, num_genes: int, hidden_dim: int = 100):
        """
        Initializes the MLP for the ODE function.

        Args:
            num_genes (int): The number of genes in the system (input/output dim).
            hidden_dim (int): The dimension of the hidden layer.
        """
        super(ODEFunc, self).__init__()
        
        # The network learns the change (derivative) of gene expression
        self.net = nn.Sequential(
            nn.Linear(num_genes, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_genes),
        )
        
        # Initialize weights for stability
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the function f.

        Args:
            t (torch.Tensor): Time, required by the ODE solver interface but not used here.
            x (torch.Tensor): The state of the system (gene expression levels) 
                              of shape [batch_size, num_genes].

        Returns:
            torch.Tensor: The derivative dx/dt of shape [batch_size, num_genes].
        """
        # Handle the batch dimension properly
        # x shape is [batch_size, num_genes] where batch_size is typically 1
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)

class NeuralODE(nn.Module):
    """
    A wrapper for the Neural ODE model. It uses an ODE solver to integrate the
    learned ODE function over time.
    """
    def __init__(self, ode_func: ODEFunc, solver: str = 'dopri5'):
        """
        Initializes the Neural ODE model.

        Args:
            ode_func (ODEFunc): The MLP that defines the system's dynamics.
            solver (str): The ODE solver to use. 'dopri5' is a good default.
        """
        super(NeuralODE, self).__init__()
        self.ode_func = ode_func
        self.solver = solver

    def forward(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Solves the ODE for a given initial condition and time points.

        Args:
            x0 (torch.Tensor): The initial state (gene expression at t=0) 
                               of shape [1, num_genes].
            t (torch.Tensor): The time points to solve for.

        Returns:
            torch.Tensor: The predicted trajectories of shape [num_times, 1, num_genes].
        """
        # The `odeint` function integrates the `ode_func` from the initial state `x0`
        # over the time points `t`.
        return odeint(self.ode_func, x0, t, method=self.solver)