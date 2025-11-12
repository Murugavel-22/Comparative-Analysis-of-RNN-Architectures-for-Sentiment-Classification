"""
Utility functions for the sentiment classification project.
"""
import torch
import random
import numpy as np
import os


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_device():
    """Get the device (CPU or CUDA) for training."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        return device
    else:
        print("CUDA not available, using CPU")
        return torch.device('cpu')


def save_metrics(metrics, filepath='results/metrics.csv'):
    """Save metrics to CSV file."""
    import pandas as pd
    
    # Create DataFrame if metrics is a list of dicts
    if isinstance(metrics, list):
        df = pd.DataFrame(metrics)
    else:
        df = pd.DataFrame([metrics])
    
    # Append to existing file or create new one
    if os.path.exists(filepath):
        existing_df = pd.read_csv(filepath)
        df = pd.concat([existing_df, df], ignore_index=True)
    
    df.to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath='results/metrics.csv'):
    """Load metrics from CSV file."""
    import pandas as pd
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    return pd.DataFrame()

