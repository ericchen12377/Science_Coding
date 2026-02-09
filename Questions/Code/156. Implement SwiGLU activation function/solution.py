"""
156. Implement SwiGLU activation function

SwiGLU is a variant of the Gated Linear Unit (GLU) that uses the Swish activation function.
It's used in state-of-the-art LLMs like LLaMA and PaLM.

Formula: SwiGLU(x, W, V, b, c) = Swish_β(xW + b) ⊗ (xV + c)
where Swish_β(x) = x * sigmoid(βx)
and ⊗ denotes element-wise multiplication
"""

import numpy as np


def swish(x, beta=1.0):
    """
    Swish activation function: x * sigmoid(beta * x)
    
    Args:
        x: Input array
        beta: Scaling parameter (default=1.0)
    
    Returns:
        Swish-activated output
    """
    return x * (1 / (1 + np.exp(-beta * x)))


def swiglu(x, W, V, b, c, beta=1.0):
    """
    SwiGLU activation function.
    
    Args:
        x: Input tensor of shape (batch_size, input_dim)
        W: Weight matrix for gate, shape (input_dim, output_dim)
        V: Weight matrix for value, shape (input_dim, output_dim)
        b: Bias for gate, shape (output_dim,)
        c: Bias for value, shape (output_dim,)
        beta: Swish parameter (default=1.0)
    
    Returns:
        Output tensor of shape (batch_size, output_dim)
    """
    # Gate branch: apply Swish activation
    gate = x @ W + b
    gate_activated = swish(gate, beta)
    
    # Value branch: linear transformation
    value = x @ V + c
    
    # Element-wise multiplication (gating)
    output = gate_activated * value
    
    return output


class SwiGLU:
    """
    SwiGLU layer implementation as a class.
    """
    def __init__(self, input_dim, output_dim, beta=1.0):
        """
        Initialize SwiGLU layer.
        
        Args:
            input_dim: Input dimension
            output_dim: Output dimension
            beta: Swish parameter
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.beta = beta
        
        # Initialize weights using He initialization
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.V = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros(output_dim)
        self.c = np.zeros(output_dim)
    
    def forward(self, x):
        """
        Forward pass through SwiGLU layer.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        return swiglu(x, self.W, self.V, self.b, self.c, self.beta)
    
    def __call__(self, x):
        return self.forward(x)


def swiglu_ffn(x, hidden_dim_multiplier=4):
    """
    SwiGLU Feed-Forward Network as used in LLaMA.
    
    In LLaMA, the FFN uses SwiGLU and expands the hidden dimension.
    Architecture: input_dim -> hidden_dim -> input_dim
    
    Args:
        x: Input tensor of shape (batch_size, input_dim)
        hidden_dim_multiplier: Multiplier for hidden dimension (default=4)
    
    Returns:
        Output tensor of shape (batch_size, input_dim)
    """
    batch_size, input_dim = x.shape
    hidden_dim = int(input_dim * hidden_dim_multiplier)
    
    # First layer: input_dim -> hidden_dim with SwiGLU
    layer1 = SwiGLU(input_dim, hidden_dim)
    hidden = layer1(x)
    
    # Second layer: hidden_dim -> input_dim (linear projection)
    W_out = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / hidden_dim)
    b_out = np.zeros(input_dim)
    output = hidden @ W_out + b_out
    
    return output


# ============================================================================
# Test Cases
# ============================================================================

def test_swish():
    """Test Swish activation function."""
    print("=" * 60)
    print("Test 1: Swish Activation")
    print("=" * 60)
    
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    result = swish(x, beta=1.0)
    
    print(f"Input: {x}")
    print(f"Swish(x): {result}")
    print(f"Expected properties:")
    print(f"  - Swish(0) ≈ 0: {result[2]:.6f}")
    print(f"  - Swish is smooth and non-monotonic")
    print()


def test_swiglu_basic():
    """Test basic SwiGLU functionality."""
    print("=" * 60)
    print("Test 2: Basic SwiGLU")
    print("=" * 60)
    
    # Simple example
    batch_size, input_dim, output_dim = 2, 3, 4
    
    x = np.random.randn(batch_size, input_dim)
    W = np.random.randn(input_dim, output_dim)
    V = np.random.randn(input_dim, output_dim)
    b = np.zeros(output_dim)
    c = np.zeros(output_dim)
    
    result = swiglu(x, W, V, b, c)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {result.shape}")
    print(f"Expected output shape: ({batch_size}, {output_dim})")
    print(f"Shape matches: {result.shape == (batch_size, output_dim)}")
    print()


def test_swiglu_class():
    """Test SwiGLU class implementation."""
    print("=" * 60)
    print("Test 3: SwiGLU Class")
    print("=" * 60)
    
    input_dim, output_dim = 8, 16
    batch_size = 4
    
    # Create layer
    layer = SwiGLU(input_dim, output_dim, beta=1.0)
    
    # Forward pass
    x = np.random.randn(batch_size, input_dim)
    output = layer(x)
    
    print(f"Input dimension: {input_dim}")
    print(f"Output dimension: {output_dim}")
    print(f"Batch size: {batch_size}")
    print(f"Output shape: {output.shape}")
    print(f"Weight W shape: {layer.W.shape}")
    print(f"Weight V shape: {layer.V.shape}")
    print()


def test_gating_mechanism():
    """Test that SwiGLU properly gates information."""
    print("=" * 60)
    print("Test 4: Gating Mechanism")
    print("=" * 60)
    
    # Create a scenario where gate is near zero
    x = np.array([[1.0, 2.0, 3.0]])
    
    # W designed to produce large negative values (gate closes)
    W = np.array([[-10.0], [-10.0], [-10.0]])
    V = np.array([[1.0], [1.0], [1.0]])
    b = np.array([0.0])
    c = np.array([0.0])
    
    result_closed = swiglu(x, W, V, b, c)
    
    # W designed to produce large positive values (gate opens)
    W_open = np.array([[10.0], [10.0], [10.0]])
    result_open = swiglu(x, W_open, V, b, c)
    
    print(f"Input: {x}")
    print(f"Gate closed (negative weights): {result_closed[0]}")
    print(f"Gate open (positive weights): {result_open[0]}")
    print(f"Gate effectively controls information flow")
    print()


def test_comparison_with_glu():
    """Compare SwiGLU with standard GLU (using sigmoid)."""
    print("=" * 60)
    print("Test 5: SwiGLU vs GLU")
    print("=" * 60)
    
    x = np.array([[1.0, 2.0, 3.0]])
    W = np.array([[0.5, -0.3], [0.2, 0.4], [-0.1, 0.6]])
    V = np.array([[0.3, 0.5], [-0.2, 0.1], [0.4, -0.3]])
    b = np.zeros(2)
    c = np.zeros(2)
    
    # SwiGLU
    swiglu_result = swiglu(x, W, V, b, c, beta=1.0)
    
    # Standard GLU (sigmoid gate)
    gate_glu = 1 / (1 + np.exp(-(x @ W + b)))
    value_glu = x @ V + c
    glu_result = gate_glu * value_glu
    
    print(f"Input: {x}")
    print(f"SwiGLU output: {swiglu_result}")
    print(f"GLU output: {glu_result}")
    print(f"Difference: {np.abs(swiglu_result - glu_result)}")
    print(f"SwiGLU uses Swish (x*sigmoid(x)) instead of just sigmoid(x)")
    print()


def test_llama_style_ffn():
    """Test LLaMA-style FFN with SwiGLU."""
    print("=" * 60)
    print("Test 6: LLaMA-style FFN with SwiGLU")
    print("=" * 60)
    
    batch_size, seq_len, d_model = 2, 10, 64
    
    # Simulate transformer hidden states
    x = np.random.randn(batch_size * seq_len, d_model)
    
    output = swiglu_ffn(x, hidden_dim_multiplier=4)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Hidden dimension multiplier: 4")
    print(f"Hidden dimension: {d_model * 4}")
    print(f"Architecture: {d_model} -> {d_model * 4} (SwiGLU) -> {d_model}")
    print()


def test_beta_parameter():
    """Test effect of beta parameter in Swish."""
    print("=" * 60)
    print("Test 7: Beta Parameter Effect")
    print("=" * 60)
    
    x = np.array([[1.0, 2.0, 3.0]])
    W = np.random.randn(3, 4)
    V = np.random.randn(3, 4)
    b = np.zeros(4)
    c = np.zeros(4)
    
    beta_values = [0.5, 1.0, 2.0]
    
    print(f"Input: {x}")
    for beta in beta_values:
        result = swiglu(x, W, V, b, c, beta=beta)
        print(f"Beta={beta}: mean={result.mean():.4f}, std={result.std():.4f}")
    
    print(f"\nBeta controls the 'steepness' of the Swish activation")
    print()


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("SwiGLU Activation Function - Comprehensive Tests")
    print("=" * 60 + "\n")
    
    # User's test case: zero input should produce zero output
    print("=" * 60)
    print("Test 0: Zero Input (User Test Case)")
    print("=" * 60)
    layer = SwiGLU(4, 2)  # input_dim=4, output_dim=2
    result = layer(np.zeros((1, 4)))
    print(f"Input: np.zeros((1, 4))")
    print(f"Output: {np.round(result, 4)}")
    print(f"Expected: [[0., 0.]]")
    print(f"Test passed: {np.allclose(result, 0.0)}")
    print()
    
    test_swish()
    test_swiglu_basic()
    test_swiglu_class()
    test_gating_mechanism()
    test_comparison_with_glu()
    test_llama_style_ffn()
    test_beta_parameter()
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
