import math

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

# Input layer (2 inputs)
x1 = 0.5
x2 = 0.8

# Weights for hidden layer
w1 = 0.2
w2 = 0.4
w3 = 0.3
w4 = 0.1

# Bias for hidden layer
b1 = 0.1
b2 = 0.2

# Hidden layer computation
h1_input = (x1 * w1) + (x2 * w2) + b1
h2_input = (x1 * w3) + (x2 * w4) + b2

h1_output = sigmoid(h1_input)
h2_output = sigmoid(h2_input)

# Weights for output layer
w5 = 0.6
w6 = 0.9

# Bias for output layer
b3 = 0.3

# Output layer computation
output_input = (h1_output * w5) + (h2_output * w6) + b3
final_output = sigmoid(output_input)

# Display results
print("Input Layer:")
print("x1 =", x1, ", x2 =", x2)

print("\nHidden Layer:")
print("h1 output =", round(h1_output, 4))
print("h2 output =", round(h2_output, 4))

print("\nOutput Layer:")
print("Final Output =", round(final_output, 4))
