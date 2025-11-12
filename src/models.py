"""
RNN model architectures for sentiment classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SentimentRNN(nn.Module):
    """
    RNN-based model for sentiment classification.
    
    Supports:
    - RNN, LSTM, or Bidirectional LSTM
    - Different activation functions (Sigmoid, ReLU, Tanh)
    - Dropout for regularization
    - Gradient clipping support
    """
    
    def __init__(self, vocab_size, embedding_dim=100, hidden_size=64, 
                 num_layers=2, architecture='RNN', activation='relu', 
                 dropout=0.4, bidirectional=False):
        """
        Initialize the model.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings (default: 100)
            hidden_size: Size of hidden layers (default: 64)
            num_layers: Number of RNN layers (default: 2)
            architecture: 'RNN', 'LSTM', or 'Bidirectional LSTM'
            activation: 'sigmoid', 'relu', or 'tanh'
            dropout: Dropout rate (default: 0.4)
            bidirectional: Whether to use bidirectional RNN (for Bidirectional LSTM)
        """
        super(SentimentRNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.architecture = architecture
        self.activation = activation
        self.dropout = dropout
        self.bidirectional = bidirectional
        
        # Determine if bidirectional based on architecture name
        if 'bidirectional' in architecture.lower() or 'Bidirectional' in architecture:
            self.bidirectional = True
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # RNN layer - check if architecture contains RNN or LSTM
        arch_upper = architecture.upper()
        if 'RNN' in arch_upper and 'LSTM' not in arch_upper:
            self.rnn = nn.RNN(
                embedding_dim, 
                hidden_size, 
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=self.bidirectional
            )
        elif 'LSTM' in arch_upper:
            self.rnn = nn.LSTM(
                embedding_dim, 
                hidden_size, 
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=self.bidirectional
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Determine output size (doubled if bidirectional)
        rnn_output_size = hidden_size * (2 if self.bidirectional else 1)
        
        # Hidden layers
        self.fc1 = nn.Linear(rnn_output_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.dropout_layer = nn.Dropout(dropout)
        
        # Output layer (binary classification)
        self.fc_out = nn.Linear(hidden_size, 1)
        
        # Activation function
        if activation.lower() == 'relu':
            self.activation_fn = F.relu
        elif activation.lower() == 'tanh':
            self.activation_fn = torch.tanh
        elif activation.lower() == 'sigmoid':
            self.activation_fn = torch.sigmoid
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length)
        
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # RNN
        rnn_out, hidden = self.rnn(embedded)
        
        # Get the last output
        # For bidirectional RNNs, PyTorch automatically concatenates forward and backward
        # outputs, so rnn_out[:, -1, :] already contains [forward; backward]
        rnn_final = rnn_out[:, -1, :]  # (batch_size, hidden_size) or (batch_size, hidden_size*2) if bidirectional
        
        # Fully connected layers with activation
        out = self.fc1(rnn_final)
        out = self.activation_fn(out)
        out = self.dropout_layer(out)
        
        out = self.fc2(out)
        out = self.activation_fn(out)
        out = self.dropout_layer(out)
        
        # Output layer with sigmoid for binary classification
        out = self.fc_out(out)
        out = torch.sigmoid(out)
        
        return out
    
    def get_model_info(self):
        """Return a dictionary with model configuration."""
        return {
            'architecture': self.architecture,
            'activation': self.activation,
            'vocab_size': self.vocab_size,
            'embedding_dim': self.embedding_dim,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'bidirectional': self.bidirectional,
            'dropout': self.dropout
        }

