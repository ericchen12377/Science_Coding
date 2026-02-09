import numpy as np

def apply_rope_2d(vector, position, theta_base=10000):
    """
    Applies Rotary Positional Embedding to a 2D vector.
    """
    # 1. Calculate the rotation angle (theta) for this dimension
    # In a full model, theta depends on the dimension index
    theta = 1.0 / (theta_base ** (0 / 2)) # Simplified for 2D
    m_theta = position * theta
    
    # 2. Extract x and y
    x, y = vector[0], vector[1]
    
    # 3. Apply the rotation matrix
    x_rotated = x * np.cos(m_theta) - y * np.sin(m_theta)
    y_rotated = x * np.sin(m_theta) + y * np.cos(m_theta)
    
    return np.array([x_rotated, y_rotated])

# --- Example Usage ---
# A simple word embedding vector
v = np.array([1.0, 0.0])

# Rotate it based on different positions in a sentence
pos0 = apply_rope_2d(v, position=0)
pos1 = apply_rope_2d(v, position=1)
pos2 = apply_rope_2d(v, position=2)

print(f"Position 0: {pos0.round(2)}")
print(f"Position 1: {pos1.round(2)}")
print(f"Position 2: {pos2.round(2)}")