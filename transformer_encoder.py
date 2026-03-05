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


def softmax(x):
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(X, W_Q, W_K, W_V):
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    dk = Q.shape[-1]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(dk)
    weights = softmax(scores)
    return weights @ V


def layer_norm(x, eps=1e-6):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def ffn(x, W1, b1, W2, b2):
    hidden = np.maximum(0, x @ W1 + b1)
    return hidden @ W2 + b2


print("\nFunções de atenção, normalização e FFN definidas com sucesso.")


d_ff = 256
N = 6

encoder_weights = []
for _ in range(N):
    layer = {
        "W_Q": np.random.randn(d_model, d_model),
        "W_K": np.random.randn(d_model, d_model),
        "W_V": np.random.randn(d_model, d_model),
        "W1": np.random.randn(d_model, d_ff),
        "b1": np.random.randn(d_ff),
        "W2": np.random.randn(d_ff, d_model),
        "b2": np.random.randn(d_model),
    }
    encoder_weights.append(layer)

Z = X.copy()
for i, layer in enumerate(encoder_weights):
    X_att = scaled_dot_product_attention(Z, layer["W_Q"], layer["W_K"], layer["W_V"])
    X_norm1 = layer_norm(Z + X_att)
    X_ffn = ffn(X_norm1, layer["W1"], layer["b1"], layer["W2"], layer["b2"])
    X_out = layer_norm(X_norm1 + X_ffn)
    Z = X_out

print(f"\nFormato do tensor de saída Z após {N} camadas: {Z.shape}")
print(f"(BatchSize={Z.shape[0]}, SequenceLength={Z.shape[1]}, d_model={Z.shape[2]})")
print(f"\nRepresentação Z (vetor da primeira palavra após encoder):\n{Z[0, 0, :8]}...")
