import numpy as np

def layer_normalization(X, gamma, beta, epsilon=1e-5):
    """
    Perform Layer Normalization on the input tensor X.
    
    Args:
        X: Input tensor of shape (batch, seq_len, d_model)
        gamma: Scale parameter of shape (d_model,) or broadcastable to X
        beta: Shift parameter of shape (d_model,) or broadcastable to X
        epsilon: Small constant for numerical stability
    
    Returns:
        Normalized tensor of the same shape as X
    """
    # Compute mean and variance across the feature dimension (last axis)
    # axis=-1: Calculate along the last dimension (d_model), normalizing each token's features.
    # keepdims=True: Keep the rank of the array (batch, seq_len, 1) to enable correct broadcasting during subtraction.
    mean = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, keepdims=True)
    
    # Normalize
    X_hat = (X - mean) / np.sqrt(var + epsilon)
    
    # Scale and shift
    out = gamma * X_hat + beta
    
    return out

if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.randn(2, 2, 3)
    print("Input X:\n", X)
    gamma = np.ones(3).reshape(1, 1, -1)
    print("Gamma:\n", gamma)
    beta = np.zeros(3).reshape(1, 1, -1)
    print("Beta:\n", beta)
    
    result = layer_normalization(X, gamma, beta)    
    
    print("Computed Output:\n", result)
    print("\nRounded Output:\n", np.round(result, 3))
    
    expected_output = np.array([
        [
            [0.47373971, -1.39079736, 0.91705765],
            [1.41420326, -0.70711154, -0.70709172]
        ],
        [
            [1.13192477, 0.16823009, -1.30015486],
            [1.4141794, -0.70465482, -0.70952458]
        ]
    ])
    
    # Check if the output is close to the expected output
    if np.allclose(result, expected_output, atol=1e-5):
        print("\nTest passed!")
    else:
        print("\nTest failed!")
