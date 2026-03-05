# Transformer Encoder From Scratch

Implementação do Forward Pass de um Transformer Encoder completo usando apenas Python, NumPy e Pandas, conforme o artigo "Attention Is All You Need" (Vaswani et al., 2017).

## Requisitos

- Python 3.x
- numpy
- pandas

Instale as dependências:

```bash
pip install numpy pandas
```

## Como rodar

```bash
python transformer_encoder.py
```

## O que o código faz

1. **Passo 1 - Preparação dos Dados**: cria um vocabulário com pandas, converte a frase de entrada em IDs e gera o tensor de embeddings com formato `(BatchSize, SequenceLength, d_model)`.

2. **Passo 2 - Motor Matemático**: implementa as funções:
   - `scaled_dot_product_attention`: calcula `softmax(QK^T / sqrt(dk)) * V`
   - `layer_norm`: normalização de camada por mean e variância no eixo dos features
   - `ffn`: rede feed-forward com ativação ReLU e duas projeções lineares

3. **Passo 3 - Encoder Stack**: empilha N=6 camadas idênticas. Cada camada segue o fluxo:
   ```
   X_att   = SelfAttention(X)
   X_norm1 = LayerNorm(X + X_att)
   X_ffn   = FFN(X_norm1)
   X_out   = LayerNorm(X_norm1 + X_ffn)
   ```
   O tensor entra na Camada 1 com shape `(1, 7, 64)` e sai da Camada 6 com o mesmo shape, mas com representações contextualizadas (vetor Z).
