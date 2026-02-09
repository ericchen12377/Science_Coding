
import numpy as np

def train_neuron(features, labels, initial_weights, initial_bias, learning_rate, epochs):
    """
    Train a single neuron with sigmoid activation using backpropagation and MSE loss.
    
    Args:
        features: List of feature vectors (list of lists)
        labels: List of true binary labels (list)
        initial_weights: Initial weights vector (list)
        initial_bias: Initial bias (float)
        learning_rate: Learning rate (float)
        epochs: Number of epochs (int)
        
    Returns:
        updated_weights: List of updated weights
        updated_bias: Updated bias
        mse_values: List of MSE values for each epoch
    """
    weights = np.array(initial_weights)
    bias = initial_bias
    X = np.array(features)
    y = np.array(labels)
    
    mse_values = []
    
    for _ in range(epochs):
        # Forward pass
        # z = w.x + b
        z = np.dot(X, weights) + bias
        # a = sigmoid(z)
        predictions = 1 / (1 + np.exp(-z))
        
        # Compute MSE Loss
        mse = np.mean((predictions - y) ** 2)
        mse_values.append(round(mse, 4))
        
        # Backpropagation
        # dL/dprediction = 2 * (prediction - y) / N
        # dprediction/dz = prediction * (1 - prediction)
        # dz/dw = x
        # dz/db = 1
        
        # Chain rule:
        # dL/dw = dL/dprediction * dprediction/dz * dz/dw
        #       = (2/N) * (prediction - y) * prediction * (1 - prediction) * x
        
        N = len(y)
        error = predictions - y
        
        # Gradient of MSE with respect to z
        # dL/dz = (2/N) * (predictions - y) * predictions * (1 - predictions)
        # However, for MSE loss with sigmoid, the gradient is often simplified or computed as is.
        # Let's follow straightforward chain rule for MSE.
        
        d_mse_d_pred = 2 * error / N
        d_pred_d_z = predictions * (1 - predictions)
        delta = d_mse_d_pred * d_pred_d_z
        
        # Gradients
        d_weights = np.dot(X.T, delta)
        d_bias = np.sum(delta)
        
        # Update weights and bias
        weights -= learning_rate * d_weights
        bias -= learning_rate * d_bias
        
    return weights.tolist(), bias, mse_values

if __name__ == "__main__":
    features = [
        [1.0, 2.0],
        [2.0, 1.0],
        [-1.0, -2.0]
    ]
    labels = [1, 0, 0]
    initial_weights = [0.1, -0.2]
    initial_bias = 0.0
    learning_rate = 0.1
    epochs = 2
    
    updated_weights, updated_bias, mse_values = train_neuron(
        features, labels, initial_weights, initial_bias, learning_rate, epochs
    )
    
    print("Updated Weights:", [round(w, 4) for w in updated_weights])
    print("Updated Bias:", round(updated_bias, 4))
    print("MSE Values:", mse_values)
    
    expected_weights = [0.1036, -0.1425]
    expected_bias = -0.0167
    expected_mse = [0.3033, 0.2942]
    
    weights_match = np.allclose(updated_weights, expected_weights, atol=1e-4)
    bias_match = np.isclose(updated_bias, expected_bias, atol=1e-4)
    mse_match = np.allclose(mse_values, expected_mse, atol=1e-4)
    
    if weights_match and bias_match and mse_match:
        print("\nTest passed!")
    else:
        print("\nTest failed!")
