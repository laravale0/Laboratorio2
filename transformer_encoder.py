import numpy as np
import pandas as pd

np.random.seed(42)

vocab = {
    "o": 0,
    "banco": 1,
    "bloqueou": 2,
    "meu": 3,
    "cartao": 4,
    "de": 5,
    "credito": 6,
}

df_vocab = pd.DataFrame(list(vocab.items()), columns=["word", "id"])
print("Vocabulário:")
print(df_vocab.to_string(index=False))

sentence = "o banco bloqueou meu cartao de credito"
tokens = sentence.split()
token_ids = [vocab[t] for t in tokens]
print(f"\nFrase: '{sentence}'")
print(f"Token IDs: {token_ids}")

d_model = 64
vocab_size = len(vocab)

embedding_table = np.random.randn(vocab_size, d_model)

X = embedding_table[token_ids]
X = X[np.newaxis, :, :]

print(f"\nFormato do tensor de entrada X: {X.shape}")
print(f"(BatchSize={X.shape[0]}, SequenceLength={X.shape[1]}, d_model={X.shape[2]})")
