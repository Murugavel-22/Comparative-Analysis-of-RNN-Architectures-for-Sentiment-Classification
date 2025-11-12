"""
Data preprocessing for IMDb sentiment classification.
"""
import pandas as pd
import numpy as np
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os


def clean_text(text):
    """
    Clean text by lowercasing and removing punctuation/special characters.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove punctuation and special characters, keep only alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_data(data_path='data/IMDB Dataset.csv', vocab_size=10000, max_length=50, 
                   test_split=0.5, save_tokenizer=True, data_dir='data'):
    """
    Preprocess the IMDb dataset.
    
    Args:
        data_path: Path to the CSV file
        vocab_size: Number of most frequent words to keep
        max_length: Maximum sequence length (padding/truncation)
        test_split: Fraction of data to use for testing (0.5 = 50/50 split)
        save_tokenizer: Whether to save the tokenizer
    
    Returns:
        X_train, X_test, y_train, y_test, tokenizer, vocab_size
    """
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    print(f"Total samples: {len(df)}")
    print(f"Positive samples: {sum(df['sentiment'] == 'positive')}")
    print(f"Negative samples: {sum(df['sentiment'] == 'negative')}")
    
    # Clean text
    print("Cleaning text...")
    df['review_cleaned'] = df['review'].apply(clean_text)
    
    # Convert sentiment to binary (0 = negative, 1 = positive)
    df['sentiment_binary'] = (df['sentiment'] == 'positive').astype(int)
    
    # Split data (50/50 as per requirements)
    split_idx = int(len(df) * test_split)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"\nTrain samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Tokenize
    print("\nTokenizing...")
    tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
    tokenizer.fit_on_texts(train_df['review_cleaned'])
    
    # Convert texts to sequences
    X_train = tokenizer.texts_to_sequences(train_df['review_cleaned'])
    X_test = tokenizer.texts_to_sequences(test_df['review_cleaned'])
    
    # Pad/truncate sequences
    print(f"Padding/truncating to length {max_length}...")
    X_train = pad_sequences(X_train, maxlen=max_length, padding='post', truncating='post')
    X_test = pad_sequences(X_test, maxlen=max_length, padding='post', truncating='post')
    
    # Get labels
    y_train = train_df['sentiment_binary'].values
    y_test = test_df['sentiment_binary'].values
    
    # Save tokenizer if requested
    if save_tokenizer:
        os.makedirs(data_dir, exist_ok=True)
        tokenizer_path = os.path.join(data_dir, 'tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"Tokenizer saved to {tokenizer_path}")
    
    # Print statistics
    print(f"\nVocabulary size: {vocab_size}")
    print(f"Sequence length: {max_length}")
    print(f"Average review length (train): {np.mean([len(seq) for seq in X_train]):.2f}")
    print(f"Average review length (test): {np.mean([len(seq) for seq in X_test]):.2f}")
    
    return X_train, X_test, y_train, y_test, tokenizer, vocab_size


if __name__ == '__main__':
    # Test preprocessing
    X_train, X_test, y_train, y_test, tokenizer, vocab_size = preprocess_data(
        data_path='data/IMDB Dataset.csv',
        vocab_size=10000,
        max_length=50
    )
    print("\nPreprocessing complete!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

