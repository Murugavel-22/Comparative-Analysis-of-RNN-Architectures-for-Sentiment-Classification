"""
Training script for sentiment classification models.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import os
import sys
from sklearn.metrics import accuracy_score, f1_score

# Add parent directory to path to import modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.models import SentimentRNN
from src.utils import set_seed, get_device


class ReviewDataset(Dataset):
    """Dataset class for reviews."""
    
    def __init__(self, X, y):
        self.X = torch.LongTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    for batch_X, batch_y in dataloader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device).unsqueeze(1)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping if specified
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            
            # Convert predictions to binary
            preds = (outputs > 0.5).cpu().numpy()
            all_preds.extend(preds.flatten())
            all_labels.extend(batch_y.cpu().numpy().flatten())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, accuracy, f1


def train_model(X_train, y_train, X_test, y_test, vocab_size, 
                architecture='RNN', activation='relu', optimizer_name='adam',
                seq_length=50, grad_clipping=None, epochs=10, batch_size=32,
                embedding_dim=100, hidden_size=64, num_layers=2, dropout=0.4):
    """
    Train a sentiment classification model.
    
    Returns:
        Dictionary with training results and metrics
    """
    # Set seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = ReviewDataset(X_train, y_train)
    test_dataset = ReviewDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    bidirectional = 'Bidirectional' in architecture or 'bidirectional' in architecture.lower()
    model = SentimentRNN(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        architecture=architecture,
        activation=activation,
        dropout=dropout,
        bidirectional=bidirectional
    ).to(device)
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Optimizer
    if optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(model.parameters())
    elif optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=0.01)
    elif optimizer_name.lower() == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters())
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    # Training loop
    train_losses = []
    test_losses = []
    test_accuracies = []
    test_f1_scores = []
    epoch_times = []
    
    print(f"\nTraining {architecture} model...")
    print(f"Configuration: Activation={activation}, Optimizer={optimizer_name}, "
          f"Seq Length={seq_length}, Grad Clipping={grad_clipping}")
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, 
                                 device, grad_clip=grad_clipping)
        train_losses.append(train_loss)
        
        # Evaluate
        test_loss, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        test_f1_scores.append(test_f1)
        
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Test Loss: {test_loss:.4f}, "
              f"Test Acc: {test_acc:.4f}, "
              f"Test F1: {test_f1:.4f}, "
              f"Time: {epoch_time:.2f}s")
    
    # Calculate average epoch time
    avg_epoch_time = np.mean(epoch_times)
    
    # Final metrics
    final_accuracy = test_accuracies[-1]
    final_f1 = test_f1_scores[-1]
    
    results = {
        'Model': architecture,
        'Activation': activation,
        'Optimizer': optimizer_name,
        'Seq Length': seq_length,
        'Grad Clipping': 'Yes' if grad_clipping else 'No',
        'Accuracy': final_accuracy,
        'F1': final_f1,
        'Epoch Time (s)': avg_epoch_time,
        'train_losses': train_losses,
        'test_losses': test_losses,
        'test_accuracies': test_accuracies,
        'test_f1_scores': test_f1_scores,
        'epoch_times': epoch_times
    }
    
    return results


if __name__ == '__main__':
    # Example usage
    print("This script should be called from the main experiment runner.")
    print("See evaluate.py for the main experiment loop.")

