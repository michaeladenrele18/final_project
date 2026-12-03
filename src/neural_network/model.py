
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Configurable multilayer perceptron for regression."""

    def __init__(
        self,
        input_dim=29,
        hidden_layers=(64, 64, 64),
        activation="relu",
        output_dim=1
    ):
        # Initialize the parent PyTorch module
        super().__init__()

        # Store the model configuration
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.activation_name = activation.lower()
        self.output_dim = output_dim

        # Store supported activation functions
        activation_functions = {
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh
        }

        # Validate the selected activation function
        if self.activation_name not in activation_functions:
            raise ValueError(
                f"Unsupported activation: {activation}"
            )

        # Select the activation class
        activation_class = activation_functions[
            self.activation_name
        ]

        # Store the network layers
        layers = []

        # Track the input size of each layer
        previous_dim = input_dim

        # Construct each hidden layer
        for hidden_dim in hidden_layers:

            # Add a fully connected layer
            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            # Add the selected activation function
            layers.append(activation_class())

            # Update the input size for the next layer
            previous_dim = hidden_dim

        # Add the linear regression output layer
        layers.append(
            nn.Linear(previous_dim, output_dim)
        )

        # Combine all layers into a sequential model
        self.network = nn.Sequential(*layers)

        # Initialize weights and biases
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize all linear layers consistently."""

        # Iterate through the network modules
        for layer in self.network:

            # Initialize fully connected layers
            if isinstance(layer, nn.Linear):

                # Apply Xavier uniform initialization
                nn.init.xavier_uniform_(layer.weight)

                # Initialize biases to zero
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Perform forward propagation."""

        # Pass inputs through all network layers
        return self.network(x)

    def count_parameters(self):
        """Return the number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_linear_layers(self):
        """Return linear layers for gradient analysis."""

        return [
            layer for layer in self.network
            if isinstance(layer, nn.Linear)
        ]


if __name__ == "__main__":

    # Ensure reproducible initialization
    torch.manual_seed(42)

    # Create the reference model
    model = MLP(
        input_dim=29,
        hidden_layers=(64, 64, 64),
        activation="relu"
    )

    print("\nREFERENCE MODEL")
    print("-" * 40)
    print(model)

    print("\nTRAINABLE PARAMETERS")
    print("-" * 40)
    print(model.count_parameters())

    # Generate a sample input batch
    X = torch.randn(256, 29)

    # Perform forward propagation
    predictions = model(X)

    print("\nFORWARD PROPAGATION TEST")
    print("-" * 40)
    print("Input shape:", X.shape)
    print("Output shape:", predictions.shape)

    # Verify the output dimensions
    assert predictions.shape == (256, 1)

    print("\nARCHITECTURE TESTS")
    print("-" * 40)

    # Define the experimental architectures
    architectures = {
        "Shallow": (64,),
        "Medium": (64, 64, 64),
        "Deep": (64, 64, 64, 64, 64),
        "Narrow": (32, 32, 32),
        "Wide": (128, 128, 128)
    }

    # Test each architecture
    for name, hidden_layers in architectures.items():

        # Construct the model
        test_model = MLP(
            hidden_layers=hidden_layers
        )

        # Verify forward propagation
        assert test_model(X).shape == (256, 1)

        # Display its parameter count
        print(
            f"{name}: "
            f"{test_model.count_parameters():,} parameters"
        )

    print("\nACTIVATION FUNCTION TESTS")
    print("-" * 40)

    # Test each supported activation
    for activation in ["relu", "sigmoid", "tanh"]:

        # Create a model with the selected activation
        test_model = MLP(activation=activation)

        # Verify the output dimensions
        assert test_model(X).shape == (256, 1)

        print(f"{activation}: Passed")

    print("\nAll model tests passed successfully.")
