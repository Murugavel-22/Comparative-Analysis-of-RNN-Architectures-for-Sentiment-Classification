# Comparative Analysis of RNN Architectures for Sentiment Classification

This project implements and evaluates multiple Recurrent Neural Network (RNN) architectures for sentiment classification on the IMDb Movie Review Dataset.

## Project Structure

```
.
├── data/                           # Data directory
│   ├── IMDB Dataset.csv           # Dataset file
│   └── tokenizer.pkl              # Saved tokenizer
├── src/                            # Source code
│   ├── preprocess.py              # Data preprocessing
│   ├── models.py                  # Model architectures
│   ├── train.py                   # Training script
│   ├── evaluate.py                # Evaluation and experiments
│   └── utils.py                   # Utility functions
├── results/                        # Results directory
│   ├── metrics.csv                # Summary metrics table
│   └── plots/                     # Generated plots
│       ├── accuracy_f1_vs_seq_length.png
│       ├── training_loss_vs_epochs.png
│       ├── architecture_comparison.png
│       ├── optimizer_comparison.png
│       ├── activation_comparison.png
│       ├── seq_length_detailed.png
│       ├── gradient_clipping_comparison.png
│       └── training_time_comparison.png
├── requirements.txt               # Python dependencies
└── README.md                       # This file
```

## Setup Instructions

### Python Version
- Python 3.8 or higher is recommended

### Dependencies
Install all required packages using:

```bash
pip install -r requirements.txt
```

### Dataset
The project uses the IMDb Movie Review Dataset (50,000 reviews). Ensure that `IMDB Dataset.csv` is in the `data/` directory.

**Note**: The dataset should be placed in the `data/` folder before running experiments.

## Usage

### Running Experiments

To run all experiments and generate results:

```bash
python src/evaluate.py
```

This will:
1. Preprocess the data for different sequence lengths (25, 50, 100)
2. Train models with various configurations (50 unique configurations planned):
   - Architectures: RNN, LSTM, Bidirectional LSTM
   - Activation functions: Sigmoid, ReLU, Tanh
   - Optimizers: Adam, SGD, RMSProp
   - Sequence lengths: 25, 50, 100
   - Gradient clipping: Yes (clip_norm=1.0) / No
3. Generate metrics and save them to `results/metrics.csv`
4. Create all analysis plots in `results/plots/`

**Note**: The script automatically detects and uses GPU (CUDA) if available, otherwise uses CPU.

### Individual Components

#### Preprocessing
```bash
python src/preprocess.py
```

#### Training a Single Model
The training is typically done through `evaluate.py`, but you can also use `train.py` programmatically.

## Expected Runtime

- **Full experiment suite**: Several hours (depending on hardware)
- **Single model training**: ~5-15 minutes per model (depending on sequence length and architecture)
- **Preprocessing**: ~1-2 minutes per sequence length

## Output Files

### `results/metrics.csv`
Contains a summary table with columns:
- Model (Architecture)
- Activation
- Optimizer
- Seq Length
- Grad Clipping
- Accuracy
- F1
- Epoch Time (s)

### `results/plots/`
Contains generated analysis plots:
- `accuracy_f1_vs_seq_length.png`: Accuracy/F1 vs. Sequence Length
- `training_loss_vs_epochs.png`: Training Loss vs. Epochs (Best and Worst Models)
- `architecture_comparison.png`: Average Performance by Architecture
- `optimizer_comparison.png`: Average Performance by Optimizer
- `activation_comparison.png`: Average Performance by Activation Function
- `seq_length_detailed.png`: Performance vs. Sequence Length (with Error Bars)
- `gradient_clipping_comparison.png`: Effect of Gradient Clipping
- `training_time_comparison.png`: Training Time Comparison by Architecture

## Model Configuration

### Fixed Hyperparameters
- Embedding dimension: 100
- Hidden size: 64
- Number of layers: 2
- Dropout rate: 0.4
- Batch size: 32
- Loss function: Binary Cross-Entropy
- Output activation: Sigmoid
- Number of epochs: 10

### Experimental Variations
- **Architecture**: RNN, LSTM, Bidirectional LSTM
- **Activation**: Sigmoid, ReLU, Tanh
- **Optimizer**: Adam, SGD, RMSProp
- **Sequence Length**: 25, 50, 100
- **Gradient Clipping**: Yes (clip_norm=1.0), No

## Hardware Requirements

- **CPU**: Any modern CPU (training will be slower on CPU-only)
- **RAM**: At least 8GB recommended
- **GPU**: Optional but highly recommended for faster training (CUDA-compatible GPU)

The code will automatically detect and use GPU (CUDA) if available, otherwise it will use CPU. GPU usage significantly speeds up training - expect 5-10x speedup with a modern GPU compared to CPU-only training.

## Reproducibility

Random seeds are fixed for reproducibility:
- PyTorch: seed = 42
- NumPy: seed = 42
- Python random: seed = 42

## Notes

- The dataset is split 50/50 for training and testing (25,000 reviews each)
- Vocabulary size is limited to the top 10,000 most frequent words
- Text preprocessing includes: lowercasing, punctuation removal, HTML tag removal
- Sequences are padded/truncated to the specified length
- Random seeds are fixed (42) for reproducibility across all runs
- The experimental design includes 50 unique configurations organized into 4 sets:
  - Set 1: Architecture × Optimizer × Sequence Length (23 experiments)
  - Set 2: Activation × Optimizer × Seq Length 50 (9 experiments)
  - Set 3: Architecture × Gradient Clipping × Seq Lengths 25,100 (12 experiments)
  - Set 4: Activation × Gradient Clipping × Seq Length 50 (6 experiments)

