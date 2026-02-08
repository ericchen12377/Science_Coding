
import numpy as np

def masked_attention(Q, K, V, mask):
    """
    Compute masked scaled dot-product attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
        mask: Mask matrix of shape (seq_len, seq_len). 
              Values should be 1 for positions to mask out (ignore) and 0 for positions to attend to.
              Alternatively, can be boolean with True to mask out.
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    d_k = K.shape[1]
    
    # Compute dot products
    scores = np.dot(Q, K.T) / np.sqrt(d_k)
    
    # Apply mask
    # We add a large negative number where the mask is 1 (or True) so that
    # after softmax, these positions have probability close to 0.
    if mask is not None:
        scores = np.where(mask == 1, -1e9, scores)
    
    # Apply softmax row-wise
    # Subtract max for numerical stability
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Compute output
    output = np.dot(attention_weights, V)
    
    return output

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

if __name__ == "__main__":
    np.random.seed(42)
    X = np.arange(48).reshape(6,8)
    print("Input X:\n", X)
    X = np.random.permutation(X.flatten()).reshape(6, 8)
    print("Permuted X:\n", X)
    mask = np.triu(np.ones((6, 6)), k=1)
    print("Mask:\n", mask)
    
    # User's example used specific random state, let's replicate
    W_q = np.random.randint(0,4,size=(8,8))
    print("W_q:\n", W_q)
    W_k = np.random.randint(0,5,size=(8,8))
    print("W_k:\n", W_k)
    W_v = np.random.randint(0,6,size=(8,8))
    print("W_v:\n", W_v)
    
    Q, K, V = compute_qkv(X, W_q, W_k, W_v)
    print("Q:\n", Q)
    print("K:\n", K)
    print("V:\n", V)
    output = masked_attention(Q, K, V, mask)
    print("Output:\n", output)
    
    expected_output = np.array([
        [547., 490., 399., 495., 485., 439., 645., 393.],
        [547., 490., 399., 495., 485., 439., 645., 393.],
        [471., 472., 429., 538., 377., 450., 531., 362.],
        [471., 472., 429., 538., 377., 450., 531., 362.],
        [471., 472., 429., 538., 377., 450., 531., 362.],
        [471., 472., 429., 538., 377., 450., 531., 362.]
    ])
    
    if np.allclose(output, expected_output, atol=1e-5):
        print("\nTest passed!")
    else:
        print("\nTest failed!")

