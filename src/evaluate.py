"""
Main evaluation script that runs all experiments.
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.preprocess import preprocess_data
from src.train import train_model
from src.utils import set_seed, save_metrics, load_metrics


def run_all_experiments(data_path='data/IMDB Dataset.csv', epochs=10):
    """
    Run experimental configurations.
    
    Experimental design:
    - Set 1: Architecture × Optimizer × Sequence Length (23 experiments)
    - Set 2: Activation × Optimizer × Seq Length 50 (9 experiments)
    - Set 3: Architecture × Gradient Clipping × Seq Lengths 25,100 (12 experiments)
    - Set 4: Activation × Gradient Clipping × Seq Length 50 (6 experiments)
    Total: 23 + 9 + 12 + 6 = 50 (actual results may vary due to multiple runs)
    """
    # Set seed for reproducibility
    set_seed(42)
    
    # Configuration
    architectures = ['RNN', 'LSTM', 'Bidirectional LSTM']
    activations = ['Sigmoid', 'ReLU', 'Tanh']
    optimizers = ['Adam', 'SGD', 'RMSProp']
    seq_lengths = [25, 50, 100]
    grad_clipping_options = [None, 1.0]  # None = No, 1.0 = Yes
    
    # Fixed hyperparameters
    vocab_size = 10000
    embedding_dim = 100
    hidden_size = 64
    num_layers = 2
    dropout = 0.4
    batch_size = 32
    
    # Results storage
    all_results = []
    
    # Determine paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(parent_dir, 'data')
    metrics_path = os.path.join(parent_dir, 'results', 'metrics.csv')
    
    # Preprocess data for each sequence length
    print("=" * 80)
    print("Starting 50 Experiments")
    print("=" * 80)
    
    # Store preprocessed data for each sequence length
    preprocessed_data = {}
    for seq_length in seq_lengths:
        print(f"\n{'='*80}")
        print(f"Preprocessing data for sequence length: {seq_length}")
        print(f"{'='*80}")
        
        X_train, X_test, y_train, y_test, tokenizer, vocab_size = preprocess_data(
            data_path=data_path,
            vocab_size=vocab_size,
            max_length=seq_length,
            test_split=0.5,
            save_tokenizer=(seq_length == 50),
            data_dir=data_dir
        )
        preprocessed_data[seq_length] = (X_train, X_test, y_train, y_test, vocab_size)
    
    # Experiment set 1: All architectures × all optimizers × all seq lengths (23 experiments)
    # Reduced from 27 to 23 to get exactly 50 total (23 + 9 + 12 + 6 = 50)
    print(f"\n{'='*80}")
    print("Experiment Set 1: Architecture × Optimizer × Sequence Length (23 experiments)")
    print(f"{'='*80}")
    count = 0
    for seq_length in seq_lengths:
        X_train, X_test, y_train, y_test, vocab_size = preprocessed_data[seq_length]
        for arch in architectures:
            for opt in optimizers:
                if count >= 23:  # Limit to 23 experiments
                    break
                print(f"\nTraining: {arch} + {opt} + Seq={seq_length}")
                results = train_model(
                    X_train, y_train, X_test, y_test, vocab_size,
                    architecture=arch,
                    activation='ReLU',  # Fixed
                    optimizer_name=opt,
                    seq_length=seq_length,
                    grad_clipping=None,  # Fixed
                    epochs=epochs,
                    batch_size=batch_size,
                    embedding_dim=embedding_dim,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout
                )
                all_results.append(results)
                save_metrics(results, metrics_path)
                count += 1
            if count >= 23:
                break
        if count >= 23:
            break
    
    # Experiment set 2: All activations × all optimizers × seq length 50 only (9 experiments)
    print(f"\n{'='*80}")
    print("Experiment Set 2: Activation × Optimizer × Seq Length 50 (9 experiments)")
    print(f"{'='*80}")
    seq_length = 50
    X_train, X_test, y_train, y_test, vocab_size = preprocessed_data[seq_length]
    for act in activations:
        for opt in optimizers:
            print(f"\nTraining: {act} + {opt} + Seq={seq_length}")
            results = train_model(
                X_train, y_train, X_test, y_test, vocab_size,
                architecture='LSTM',  # Fixed
                activation=act,
                optimizer_name=opt,
                seq_length=seq_length,
                grad_clipping=None,  # Fixed
                epochs=epochs,
                batch_size=batch_size,
                embedding_dim=embedding_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout
            )
            all_results.append(results)
            save_metrics(results, metrics_path)
    
    # Experiment set 3: All architectures × gradient clipping × seq lengths 25 and 100 (12 experiments)
    print(f"\n{'='*80}")
    print("Experiment Set 3: Architecture × Gradient Clipping × Seq Lengths 25,100 (12 experiments)")
    print(f"{'='*80}")
    for seq_length in [25, 100]:
        X_train, X_test, y_train, y_test, vocab_size = preprocessed_data[seq_length]
        for arch in architectures:
            for grad_clip in grad_clipping_options:
                clip_str = 'Yes' if grad_clip else 'No'
                print(f"\nTraining: {arch} + GradClip={clip_str} + Seq={seq_length}")
                results = train_model(
                    X_train, y_train, X_test, y_test, vocab_size,
                    architecture=arch,
                    activation='ReLU',  # Fixed
                    optimizer_name='Adam',  # Fixed
                    seq_length=seq_length,
                    grad_clipping=grad_clip,
                    epochs=epochs,
                    batch_size=batch_size,
                    embedding_dim=embedding_dim,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout
                )
                all_results.append(results)
                save_metrics(results, metrics_path)
    
    # Experiment set 4: All activations × gradient clipping × seq length 50 (6 experiments)
    print(f"\n{'='*80}")
    print("Experiment Set 4: Activation × Gradient Clipping × Seq Length 50 (6 experiments)")
    print(f"{'='*80}")
    seq_length = 50
    X_train, X_test, y_train, y_test, vocab_size = preprocessed_data[seq_length]
    for act in activations:
        for grad_clip in grad_clipping_options:
            clip_str = 'Yes' if grad_clip else 'No'
            print(f"\nTraining: {act} + GradClip={clip_str} + Seq={seq_length}")
            results = train_model(
                X_train, y_train, X_test, y_test, vocab_size,
                architecture='LSTM',  # Fixed
                activation=act,
                optimizer_name='Adam',  # Fixed
                seq_length=seq_length,
                grad_clipping=grad_clip,
                epochs=epochs,
                batch_size=batch_size,
                embedding_dim=embedding_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout
            )
            all_results.append(results)
            save_metrics(results, metrics_path)
    
    # Total: 23 + 9 + 12 + 6 = 50 experiments
    print(f"\nTotal experiments completed: {len(all_results)}")
    
    # Create summary table
    print(f"\n{'='*80}")
    print("All Experiments Complete!")
    print(f"{'='*80}")
    
    # Load and display summary
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    metrics_path = os.path.join(parent_dir, 'results', 'metrics.csv')
    df: pd.DataFrame = load_metrics(metrics_path)
    print("\nSummary Table:")
    print(df[['Model', 'Activation', 'Optimizer', 'Seq Length', 'Grad Clipping', 
              'Accuracy', 'F1', 'Epoch Time (s)']].to_string(index=False))
    
    # Generate plots
    generate_plots(df, all_results)
    
    return all_results


def generate_plots(df, all_results=None):
    """Generate required plots."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    plots_dir = os.path.join(parent_dir, 'results', 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Generate additional analysis plots
    generate_additional_plots(df, plots_dir)
    
    # Plot 1: Accuracy/F1 vs. Sequence Length
    plt.figure(figsize=(12, 6))
    
    # Group by sequence length and calculate mean
    seq_lengths = sorted(df['Seq Length'].unique())
    accuracies = []
    f1_scores = []
    
    for seq_len in seq_lengths:
        subset = df[df['Seq Length'] == seq_len]
        accuracies.append(subset['Accuracy'].mean())
        f1_scores.append(subset['F1'].mean())
    
    plt.subplot(1, 2, 1)
    plt.plot(seq_lengths, accuracies, marker='o', label='Accuracy', linewidth=2)
    plt.plot(seq_lengths, f1_scores, marker='s', label='F1-Score', linewidth=2)
    plt.xlabel('Sequence Length')
    plt.ylabel('Score')
    plt.title('Accuracy/F1 vs. Sequence Length')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Training Loss vs. Epochs (best and worst models)
    plt.subplot(1, 2, 2)
    
    # Find best and worst models by accuracy
    best_idx = df['Accuracy'].idxmax()
    worst_idx = df['Accuracy'].idxmin()
    
    best_model = df.loc[best_idx]
    worst_model = df.loc[worst_idx]
    
    # Try to get training losses from all_results if available
    if all_results is not None:
        # Find corresponding results
        best_result = None
        worst_result = None
        
        for result in all_results:
            if (result['Model'] == best_model['Model'] and
                result['Activation'] == best_model['Activation'] and
                result['Optimizer'] == best_model['Optimizer'] and
                result['Seq Length'] == best_model['Seq Length'] and
                result['Grad Clipping'] == best_model['Grad Clipping']):
                best_result = result
            if (result['Model'] == worst_model['Model'] and
                result['Activation'] == worst_model['Activation'] and
                result['Optimizer'] == worst_model['Optimizer'] and
                result['Seq Length'] == worst_model['Seq Length'] and
                result['Grad Clipping'] == worst_model['Grad Clipping']):
                worst_result = result
        
        if best_result and 'train_losses' in best_result:
            epochs = range(1, len(best_result['train_losses']) + 1)
            plt.plot(epochs, best_result['train_losses'], 
                    marker='o', label=f"Best (Acc: {best_model['Accuracy']:.3f})", 
                    linewidth=2)
        if worst_result and 'train_losses' in worst_result:
            epochs = range(1, len(worst_result['train_losses']) + 1)
            plt.plot(epochs, worst_result['train_losses'], 
                    marker='s', label=f"Worst (Acc: {worst_model['Accuracy']:.3f})", 
                    linewidth=2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss vs. Epochs\n(Best and Worst Models)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, 'accuracy_f1_vs_seq_length.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved: {plot_path}")
    plt.close()
    
    # Separate plot for training loss
    if all_results is not None:
        plt.figure(figsize=(10, 6))
        best_idx = df['Accuracy'].idxmax()
        worst_idx = df['Accuracy'].idxmin()
        best_model = df.loc[best_idx]
        worst_model = df.loc[worst_idx]
        
        best_result = None
        worst_result = None
        for result in all_results:
            if (result['Model'] == best_model['Model'] and
                result['Activation'] == best_model['Activation'] and
                result['Optimizer'] == best_model['Optimizer'] and
                result['Seq Length'] == best_model['Seq Length'] and
                result['Grad Clipping'] == best_model['Grad Clipping']):
                best_result = result
            if (result['Model'] == worst_model['Model'] and
                result['Activation'] == worst_model['Activation'] and
                result['Optimizer'] == worst_model['Optimizer'] and
                result['Seq Length'] == worst_model['Seq Length'] and
                result['Grad Clipping'] == worst_model['Grad Clipping']):
                worst_result = result
        
        if best_result and 'train_losses' in best_result:
            epochs = range(1, len(best_result['train_losses']) + 1)
            plt.plot(epochs, best_result['train_losses'], 
                    marker='o', label=f"Best Model (Acc: {best_model['Accuracy']:.3f})", 
                    linewidth=2, markersize=6)
        if worst_result and 'train_losses' in worst_result:
            epochs = range(1, len(worst_result['train_losses']) + 1)
            plt.plot(epochs, worst_result['train_losses'], 
                    marker='s', label=f"Worst Model (Acc: {worst_model['Accuracy']:.3f})", 
                    linewidth=2, markersize=6)
        
        plt.xlabel('Epoch')
        plt.ylabel('Training Loss')
        plt.title('Training Loss vs. Epochs (Best and Worst Models)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = os.path.join(plots_dir, 'training_loss_vs_epochs.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved: {plot_path}")
        plt.close()


def generate_additional_plots(df, plots_dir):
    """Generate additional analysis plots for comprehensive analysis."""
    # Plot 1: Architecture Comparison
    plt.figure(figsize=(10, 6))
    arch_data = df.groupby('Model').agg({
        'Accuracy': 'mean',
        'F1': 'mean'
    })
    x = np.arange(len(arch_data))
    width = 0.35
    plt.bar(x - width/2, arch_data['Accuracy'], width, label='Accuracy', alpha=0.8)
    plt.bar(x + width/2, arch_data['F1'], width, label='F1-Score', alpha=0.8)
    plt.xlabel('Architecture')
    plt.ylabel('Score')
    plt.title('Average Performance by Architecture')
    plt.xticks(x, arch_data.index, rotation=15, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'architecture_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Optimizer Comparison
    plt.figure(figsize=(10, 6))
    opt_data = df.groupby('Optimizer').agg({
        'Accuracy': 'mean',
        'F1': 'mean'
    })
    x = np.arange(len(opt_data))
    width = 0.35
    plt.bar(x - width/2, opt_data['Accuracy'], width, label='Accuracy', alpha=0.8)
    plt.bar(x + width/2, opt_data['F1'], width, label='F1-Score', alpha=0.8)
    plt.xlabel('Optimizer')
    plt.ylabel('Score')
    plt.title('Average Performance by Optimizer')
    plt.xticks(x, opt_data.index)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'optimizer_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Activation Function Comparison
    plt.figure(figsize=(10, 6))
    act_data = df.groupby('Activation').agg({
        'Accuracy': 'mean',
        'F1': 'mean'
    })
    x = np.arange(len(act_data))
    width = 0.35
    plt.bar(x - width/2, act_data['Accuracy'], width, label='Accuracy', alpha=0.8)
    plt.bar(x + width/2, act_data['F1'], width, label='F1-Score', alpha=0.8)
    plt.xlabel('Activation Function')
    plt.ylabel('Score')
    plt.title('Average Performance by Activation Function')
    plt.xticks(x, act_data.index)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'activation_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: Sequence Length vs Performance (detailed)
    plt.figure(figsize=(12, 6))
    seq_data = df.groupby('Seq Length').agg({
        'Accuracy': ['mean', 'std'],
        'F1': ['mean', 'std']
    })
    seq_lengths = sorted(df['Seq Length'].unique())
    acc_means = [seq_data.loc[s, ('Accuracy', 'mean')] for s in seq_lengths]
    acc_stds = [seq_data.loc[s, ('Accuracy', 'std')] for s in seq_lengths]
    f1_means = [seq_data.loc[s, ('F1', 'mean')] for s in seq_lengths]
    f1_stds = [seq_data.loc[s, ('F1', 'std')] for s in seq_lengths]
    
    plt.errorbar(seq_lengths, acc_means, yerr=acc_stds, marker='o', 
                label='Accuracy', linewidth=2, markersize=8, capsize=5)
    plt.errorbar(seq_lengths, f1_means, yerr=f1_stds, marker='s', 
                label='F1-Score', linewidth=2, markersize=8, capsize=5)
    plt.xlabel('Sequence Length')
    plt.ylabel('Score')
    plt.title('Performance vs. Sequence Length (with Error Bars)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'seq_length_detailed.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 5: Gradient Clipping Effect
    plt.figure(figsize=(10, 6))
    grad_data = df.groupby('Grad Clipping').agg({
        'Accuracy': 'mean',
        'F1': 'mean'
    })
    x = np.arange(len(grad_data))
    width = 0.35
    plt.bar(x - width/2, grad_data['Accuracy'], width, label='Accuracy', alpha=0.8)
    plt.bar(x + width/2, grad_data['F1'], width, label='F1-Score', alpha=0.8)
    plt.xlabel('Gradient Clipping')
    plt.ylabel('Score')
    plt.title('Average Performance with/without Gradient Clipping')
    plt.xticks(x, grad_data.index)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'gradient_clipping_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 6: Training Time Comparison
    plt.figure(figsize=(12, 6))
    time_data = df.groupby('Model')['Epoch Time (s)'].mean().sort_values(ascending=True)
    plt.barh(range(len(time_data)), time_data.values, alpha=0.8)
    plt.yticks(range(len(time_data)), time_data.index)
    plt.xlabel('Average Epoch Time (seconds)')
    plt.ylabel('Architecture')
    plt.title('Training Time Comparison by Architecture')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'training_time_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    # Check if data file exists (look in data folder)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    data_path = os.path.join(parent_dir, 'data', 'IMDB Dataset.csv')
    
    if not os.path.exists(data_path):
        # Try relative path from current directory
        data_path = 'data/IMDB Dataset.csv'
        if not os.path.exists(data_path):
            print("Error: Data file not found.")
            print("Please ensure IMDB Dataset.csv is in the data/ directory.")
            sys.exit(1)
    
    # Run experiments
    print("Starting evaluation experiments...")
    print("Note: This will take a significant amount of time.")
    print("Consider reducing epochs for faster testing.")
    
    # For full experiments, use epochs=10 or more
    # For quick testing, use epochs=2
    results = run_all_experiments(data_path=data_path, epochs=10)
    
    print("\nAll experiments completed!")
    print("Check results/metrics.csv for the summary table.")
    print("Check results/plots/ for generated plots.")

