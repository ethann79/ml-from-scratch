ML from Scratch

Neural network building blocks implemented by hand in NumPy, written while learning deep learning fundamentals.

1. Two-layer neural network with backpropagation

backprop_from_scratch.ipynb trains a small neural network on scikit-learn's two-moons dataset: two interleaving half-circles that a straight line can't separate. It uses only NumPy. There's no PyTorch or autograd, so every gradient is derived and coded by hand.

Model

Input (2 features) → hidden layer (8 units, tanh) → output (1 unit, sigmoid)
Binary cross-entropy loss
Full-batch gradient descent, learning rate 1.0, 2,000 steps

Results

Data	Accuracy
Training (200 points)	100%
Test (200 new points)	[99.5]%

Gradient check: the backprop gradient matched a numerical (finite-difference) gradient to [N] significant digits, confirming the hand-derived math is correct.

What I learned

How the chain rule becomes backpropagation, and why the output error simplifies to p − y when sigmoid and cross-entropy are combined
Why weights start as small random values: identical weights would make every hidden unit learn the same thing
How the learning rate trades off training speed against stability
Running it
pip install numpy scikit-learn matplotlib

Open backprop_from_scratch.ipynb and run all cells.