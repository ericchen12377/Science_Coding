
import numpy as np

def positional_encoding(position, d_model):
    """
    Compute Positional Encoding for Transformers.
    
    Args:
        position: Sequence length (int)
        d_model: Model dimensionality (int)
    
    Returns:
        Numpy array of shape (position, d_model) with type float16
        or -1 if position is 0 or d_model <= 0.
    """
    if position == 0 or d_model <= 0:
        return -1
    
    # Initialize positional encoding matrix
    pe = np.zeros((position, d_model))
    
    # Create matrix of positions (0 to position-1)
    pos = np.arange(position).reshape(-1, 1)
    
    # Determine split point for sine/cosine
    # The example output suggests that the first half of dimensions uses sine
    # and the second half uses cosine.
    # Grouped pattern: [sin, sin, sin, sin, cos, cos, cos, cos]
    half_depth = d_model // 2
    
    # Start frequency calculation
    # We need frequencies for half the dimensions.
    # div_term = 1 / (10000^(2i/d_model))
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    
    # If d_model is odd, the split might be tricky, but assuming even d_model for standard cases.
    # Recalculate div_term to ensure it matches the half_depth size if needed, 
    # but based on "2i" formula, the inputs 0, 2, 4, 6... map to indices 0, 1, 2, 3...
    
    # Calculate arguments for trigonometric functions
    # Shape: (position, half_depth)
    args = pos * div_term
    
    # Assign Sines to the first half
    pe[:, :half_depth] = np.sin(args)
    
    # Assign Cosines to the second half
    pe[:, half_depth:] = np.cos(args)
    
    return pe.astype(np.float16)

if __name__ == "__main__":
    position = 2
    d_model = 8
    
    result = positional_encoding(position, d_model)
    
    print("Computed Output:\n", result)
    
    expected_output_roughly = np.array([
        [0., 0., 0., 0., 1., 1., 1., 1.],
        [0.8413, 0.0998, 0.01, 0.001, 0.5405, 0.995, 1., 1.]
    ], dtype=np.float16)
    
    # Note: The example output in the JSON seems to have a specific pattern that might differ 
    # slightly from standard sin/cos implementation or simplified for the example.
    # 0,0,0,0,1,1,1,1 for pos=0 is strict sin(0)=0 and cos(0)=1.
    # The example matches this exact behavior.
    
    # Let's verify standard implementation matches the provided numbers for pos=1
    # sin(1/10000^(0/8)) = sin(1) = 0.8414... (Example has 0.8413)
    # sin(1/10000^(2/8)) = sin(1/10000^0.25) = sin(1/10) = 0.0998... (matches)
    # ...
    # cos(1/10000^(0/8)) = cos(1) = 0.5403... (Example has 0.5405)
    
    print("\nExpected Output (from JSON):\n", expected_output_roughly)
    
    if isinstance(result, np.ndarray) and result.shape == (2, 8):
        print("\nShape check passed.")
        # Basic closeness check, allowing for float16 precision
        if np.allclose(result, expected_output_roughly, atol=1e-3):
             print("Values match reasonably well.")
        else:
             print("Values deviate significantly - check formula nuance.")

    # Check edge cases
    print("\nCheck invalid inputs:")
    print("pos=0:", positional_encoding(0, 8))
    print("d_model=0:", positional_encoding(2, 0))
