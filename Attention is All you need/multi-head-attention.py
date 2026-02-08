import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """
    Compute Query, Key, and Value matrices by multiplying input X with weight matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        tuple (Q, K, V) where each has the same shape as X
    """
    print("Formula: Q = X @ W_q, K = X @ W_k, V = X @ W_v")
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

def self_attention(Q, K, V):
    """
    Compute scaled dot-product attention for a single head.
    
    Args:
        Q: Query matrix of shape (seq_len, d_head)
        K: Key matrix of shape (seq_len, d_head)
        V: Value matrix of shape (seq_len, d_head)
    
    Returns:
        Attention output with the same shape as V
    """
    d_k = K.shape[1]
    
    # Compute attention scores
    scores = np.dot(Q, K.T) / np.sqrt(d_k)
    
    # Apply softmax row-wise with stability
    # Subtract max for numerical stability
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Compute output
    print("Formula: Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V")
    output = np.dot(attention_weights, V)
    
    return output

def multi_head_attention(Q, K, V, n_heads):
    """
    Split Q, K, V into multiple heads, compute self-attention for each, 
    and concatenate results.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
        
    Returns:
        Output of shape (seq_len, d_model)
    """
    seq_len, d_model = Q.shape
    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
    d_head = d_model // n_heads
    
    outputs = []
    
    # Split into heads and compute attention
    for i in range(n_heads):
        # Extract features for the i-th head
        # The splitting is conceptually reshaping to (seq_len, n_heads, d_head)
        # and taking the i-th slice.
        # Alternatively, simpler: split array along axis 1
        
        # Slicing approach:
        start = i * d_head
        end = (i + 1) * d_head
        
        Q_head = Q[:, start:end]
        K_head = K[:, start:end]
        V_head = V[:, start:end]
        
        head_output = self_attention(Q_head, K_head, V_head)
        outputs.append(head_output)
    
    print("Formula: MultiHead = Concat(head_1, ..., head_h)")
    # Concatenate results
    result = np.concatenate(outputs, axis=1)
    return result

if __name__ == "__main__":
    # Example from JSON
    X = np.array([
        [1, 2, 3, 4],
        [5, 6, 7, 8]
    ])
    
    W_q = np.eye(4)
    W_k = np.eye(4)
    W_v = np.eye(4)
    
    print("Computing Q, K, V...")
    Q, K, V = compute_qkv(X, W_q, W_k, W_v)
    
    print("Computing Multi-Head Attention (n_heads=2)...")
    result = multi_head_attention(Q, K, V, n_heads=2)
    
    print("Output shape:", result.shape)
    print("Output:\n", result)
    
    expected_shape = (2, 4)
    assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"
    print("\nTest passed!")

    print("\n--- Additional Test Case ---")
    np.random.seed(42)
    X = np.random.permutation(np.arange(16)).reshape(4, 4)
    print("Input X:\n", X)
    W_q = np.random.randint(0, 4, size=(4, 4))
    print("W_q:\n", W_q)
    W_k = np.random.randint(0, 5, size=(4, 4))
    print("W_k:\n", W_k)
    W_v = np.random.randint(0, 6, size=(4, 4))
    print("W_v:\n", W_v)
    Q, K, V = compute_qkv(X, W_q, W_k, W_v)
    print("Q:\n", Q)
    print("K:\n", K)
    print("V:\n", V)
    result = multi_head_attention(Q, K, V, n_heads=2)
    print("Result:\n", result)
    output_list = np.round(result).astype(int).tolist()
    print(output_list)
    
    expected_output = [[103, 109, 46, 99], [103, 109, 46, 99], [103, 109, 46, 99], [103, 109, 46, 99]]
    assert output_list == expected_output, f"Expected {expected_output}, got {output_list}"
    print("Additional test passed!")
