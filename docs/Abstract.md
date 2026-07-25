# Abstract

The **Universal Approximation Theorem (UAT)** for one-hidden-layer ReLU networks states that a feedforward network with a single hidden layer of Rectified Linear Unit (ReLU) neurons can approximate any continuous function on a compact domain to arbitrary accuracy—provided the hidden layer is wide enough. Depth is not required; width alone can, in principle, carry the full expressive power.

This project empirically investigates that claim by building a **single-hidden-layer neural network entirely from scratch** using only Python's NumPy library. No automatic differentiation, no deep-learning frameworks, and no pre-built layer abstractions are used. Every forward pass, loss evaluation, backward pass, and parameter update is implemented manually with explicit matrix calculus.

The classification task is **Fashion-MNIST**: 28×28 grayscale images of clothing items across 10 classes. Images are flattened to 784-dimensional vectors, normalized to $[0, 1]$, and paired with one-hot encoded labels. The network architecture is fixed at **784 → H → 10**, where $H$ is the only structural knob we scale:

- **Hidden layer:** affine transform followed by ReLU
- **Output layer:** affine transform followed by Softmax
- **Loss:** Categorical Cross-Entropy
- **Optimizer:** Mini-batch Gradient Descent ($\eta = 0.01$, batch size 64, 20 epochs)

Two experiments drive the analysis:

1. **Generalization sweep** — $H \in \{32, 64, 128, 256, 512, 1024\}$ with full 20-epoch training. Test accuracy rises from ~85.0% at $H=32$ to ~86.6% at $H=1024$, with a modest train–test gap (~2%) throughout. Wider networks improve performance, but with diminishing returns—suggesting that for this dataset and training budget, width alone does not unlock dramatically better generalization beyond a few hundred neurons.

2. **Hardware ceiling probe** — On Google Colab, hidden widths were doubled from 1024 upward with 1 epoch per configuration. Peak memory grew roughly linearly with $H$ (1.4 GB at $H=1024$ to 9.4 GB at $H=8192$). The last successful width was **$H=8192$**; at **$H=16384$** the Colab runtime exhausted available RAM and the session crashed. This defines the empirical hardware ceiling for this implementation on Colab's allocated memory (~12 GB).

The implementation enforces a strict **vectorization mandate**: all tensor operations across batches and layer dimensions use NumPy matrix algebra. Loops are permitted only for the outer training structure (epochs and mini-batch iteration), never for per-sample or per-neuron computation inside a layer.

Together, the code, plots, and documentation in this repository demonstrate that a shallow, wide ReLU network can learn a non-trivial visual classification task from first principles—and that scaling width is bounded in practice not by theory alone, but by the physical memory and compute of the machine running the experiment.
