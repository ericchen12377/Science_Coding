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


print(swish(1))

print(round(swish(0),4))