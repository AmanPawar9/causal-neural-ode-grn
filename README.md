# Causal Gene Regulatory Network Inference with Neural ODEs

This project provides a production-ready implementation for inferring causal Gene Regulatory Networks (GRNs) from time-series gene expression data using Neural Ordinary Differential Equations (Neural ODEs).

The core idea is to model the continuous-time dynamics of gene expression using a Neural ODE framework. We enforce biological constraints through sparsity regularization (L1 penalty), reflecting the biological reality that each gene is typically regulated by only a few other genes. The causal GRN is then interpreted from the learned sparse Jacobian matrix of the system's dynamics.

This implementation includes functionality to work with the **DREAM5 Network Inference Challenge** dataset as a benchmark, but also provides synthetic data generation for demonstration purposes when the original dataset is not available.

## 🧠 Key Features

- **Neural ODE Architecture**: Continuous-time modeling of gene expression dynamics
- **Sparsity Constraints**: L1 regularization for biologically plausible sparse networks  
- **Jacobian-based Inference**: Network topology extracted from learned dynamics
- **AUROC/AUPR Evaluation**: Standard metrics for network inference validation
- **Synthetic Data Generation**: Built-in sample data when DREAM5 dataset unavailable
- **Interactive Notebook**: Complete workflow with visualizations

## 📊 Dataset

The project is designed to work with the DREAM5 Network Inference Challenge (In-silico, Network 1, Size 100) dataset. Due to Synapse access requirements, manual download is required, but the system will generate synthetic demonstration data if the original dataset is not available.

---

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/causal-neural-ode-grn.git
   cd causal-neural-ode-grn
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚙️ Usage

The entire pipeline—from data loading and model training to evaluation and visualization—is orchestrated within a single Jupyter Notebook for clarity and reproducibility.

### Option 1: With DREAM5 Dataset (Recommended)

1. **Obtain DREAM5 dataset:**
   - Visit: https://www.synapse.org/#!Synapse:syn2787209/files/
   - Register/login to Synapse
   - Download the DREAM5 Network Inference Challenge data
   - Extract the files to the `data/` directory

2. **Launch Jupyter Notebook:**
   ```bash
   jupyter lab
   ```

3. **Run the analysis notebook:**
   Open `notebooks/analysis_and_visualization.ipynb` and execute the cells sequentially.

### Option 2: With Synthetic Data (Demo)

If you don't have access to the DREAM5 dataset, the notebook will automatically generate synthetic data for demonstration purposes.

1. **Launch Jupyter Notebook:**
   ```bash
   jupyter lab
   ```

2. **Run the analysis notebook:**
   Open `notebooks/analysis_and_visualization.ipynb` and execute the cells. The system will create sample data automatically.

### Expected Outputs

The notebook will automatically:
- Load or generate time-series gene expression data
- Train the Neural ODE model and save weights to `results/best_model.pth`
- Evaluate the model's performance and save metrics to `results/performance_metrics.json`
- Infer the GRN and save a visualization to `results/inferred_network.png`

---

## 📁 Project Structure

```
causal-neural-ode-grn/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── data/                        # Data directory (DREAM5 or synthetic)
│   └── .gitkeep
├── notebooks/                   # Analysis and visualization
│   └── analysis_and_visualization.ipynb
├── results/                     # Output files
│   ├── best_model.pth          # Trained model weights
│   ├── performance_metrics.json # AUROC/AUPR scores
│   └── inferred_network.png    # Network visualization
└── src/                        # Source code modules
    ├── __init__.py
    ├── data_loader.py          # Data loading and preprocessing
    ├── model.py                # Neural ODE architecture
    ├── train.py                # Model training logic
    └── evaluate.py             # Network inference and evaluation
```

---

## 🔬 Methodology

### Neural ODE Model
- **Architecture**: Multi-layer perceptron (MLP) that learns gene expression dynamics
- **Input**: Current gene expression levels (normalized to [0,1])
- **Output**: Time derivatives of gene expression
- **Solver**: Adaptive ODE solver (default: Dormand-Prince)

### Training Procedure
- **Loss Function**: MSE reconstruction loss + L1 sparsity regularization
- **Optimizer**: Adam with learning rate 1e-3
- **Regularization**: L1 penalty on all network weights to enforce sparsity
- **Duration**: 600 epochs (adjustable in notebook)

### Network Inference
- **Method**: Compute Jacobian matrix of learned dynamics function
- **Interpretation**: J[i,j] represents influence of gene j on gene i
- **Sparsity**: Thresholding based on magnitude of Jacobian elements

### Evaluation Metrics
- **AUROC**: Area Under Receiver Operating Characteristic curve
- **AUPR**: Area Under Precision-Recall curve
- Both metrics compare inferred network against ground truth adjacency matrix

---

## 🛠️ Customization

### Hyperparameters
Key parameters can be adjusted in the notebook:
- `learning_rate`: Adam optimizer learning rate (default: 1e-3)
- `num_epochs`: Training duration (default: 600)
- `l1_lambda`: Sparsity regularization strength (default: 0.02)
- `hidden_dim`: MLP hidden layer size (default: 100)

### Model Architecture
Modify `src/model.py` to experiment with:
- Different activation functions
- Multiple hidden layers
- Alternative ODE solvers
- Regularization schemes

---

## 📈 Expected Performance

With proper hyperparameter tuning on the DREAM5 dataset:
- **AUROC**: Typically 0.6-0.8 (random = 0.5, perfect = 1.0)
- **AUPR**: Varies by network density (random baseline depends on edge density)

Performance depends on:
- Dataset quality and temporal resolution
- Sparsity regularization strength
- Network architecture choices
- Training duration and convergence

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- DREAM5 Network Inference Challenge organizers
- torchdiffeq library developers
- Neural ODE methodology from Chen et al. (2018)

---

## ❓ Troubleshooting

### Common Issues

1. **Import errors**: Ensure all dependencies are installed with `pip install -r requirements.txt`
2. **CUDA issues**: The code runs on CPU by default; GPU support can be added by moving tensors to device
3. **Memory issues**: Reduce batch size or number of genes for large datasets
4. **Convergence problems**: Adjust learning rate or increase regularization strength

### Performance Tips

- Use smaller networks for initial experimentation
- Monitor loss curves to ensure proper convergence
- Experiment with different L1 lambda values for optimal sparsity
- Consider data preprocessing and normalization strategies