import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    d_k = K.shape[1]
    
    # Compute attention scores
    scores = np.dot(Q, K.T) / np.sqrt(d_k)
    
    # Apply softmax row-wise
    # Subtract max for numerical stability
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Compute output
    output = np.dot(attention_weights, V)
    
    return output

if __name__ == "__main__":
    Q = np.array([
        [1, 0],
        [0, 1]
    ])
    K = np.array([
        [1, 0],
        [0, 1]
    ])
    V = np.array([
        [1, 2],
        [3, 4]
    ])
    
    output = self_attention(Q, K, V)
    print("Computed Output:\n", output)
    
    expected_output = np.array([
        [1.660477, 2.660477],
        [2.339523, 3.339523]
    ])
    
    print("\nExpected Output:\n", expected_output)
    
    # Check if the output is close to the expected output
    if np.allclose(output, expected_output, atol=1e-5):
        print("\nTest passed!")
    else:
        print("\nTest failed!")

