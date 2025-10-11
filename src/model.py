"""
Model architecture definitions for distracted driver detection.

This module contains functions for:
- Building baseline neural network models
- Model compilation and configuration
- Model architecture utilities
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Flatten
from tensorflow.keras.regularizers import l2


def build_baseline_model(input_shape):
    """
    Build the baseline neural network model for distracted driver classification.
    
    Args:
        input_shape (tuple): Shape of input data (excluding batch dimension)
        
    Returns:
        tf.keras.Model: Compiled baseline model
    """
    model = Sequential([
        # Input layer specifying the shape of the flattened image vectors
        InputLayer(shape=input_shape),
        
        # Flatten layer in case input is not already flattened
        Flatten(),
        
        # Hidden layer with 100 neurons, ReLU activation, and L2 regularization
        Dense(
            units=100,
            activation='relu',
            kernel_regularizer=l2(0.5),  # L2 regularization factor from the paper
            name='hidden_layer'
        ),
        
        # Output layer with 10 neurons (one for each class) and softmax activation
        Dense(
            units=10,
            activation='softmax',
            name='output_layer'
        )
    ])
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with appropriate optimizer, loss, and metrics.
    
    Args:
        model (tf.keras.Model): Model to compile
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        tf.keras.Model: Compiled model
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_3_accuracy']
    )
    
    return model


def create_baseline_model(input_shape, learning_rate=0.001):
    """
    Create and compile the baseline model in one step.
    
    Args:
        input_shape (tuple): Shape of input data (excluding batch dimension)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        tf.keras.Model: Compiled baseline model ready for training
    """
    model = build_baseline_model(input_shape)
    model = compile_model(model, learning_rate)
    
    return model


# Example usage (commented out as it requires data to be loaded first):
"""
# After loading and preprocessing your data:
# X_train, X_test, y_train, y_test = load_and_preprocess_data()

# Create the model with correct input shape
model = create_baseline_model(input_shape=X_train.shape[1:])

# Print the model summary to verify the architecture
model.summary()
"""