# Layers

A layer in a neural network is a system of $n$ equations—one per neuron. In the forward pass, each neuron takes a weighted sum of its inputs, adds a bias, and (optionally) passes the result through an activation function.

## From Equations to Matrices

For 2 inputs ($x_1, x_2$) and 3 hidden neurons:

$$z_1 = w_{11} x_1 + w_{12} x_2 + b_1$$
$$z_2 = w_{21} x_1 + w_{22} x_2 + b_2$$
$$z_3 = w_{31} x_1 + w_{32} x_2 + b_3$$

Writing this for $n$ neurons with $d$ inputs using **row-major** convention (batch of samples as rows):

$$Z = X W + b$$

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $X$ | $(N \times d)$ | Batch of $N$ input vectors |
| $W$ | $(d \times n)$ | Weight matrix |
| $b$ | $(1 \times n)$ | Bias row vector (broadcast across batch) |
| $Z$ | $(N \times n)$ | Pre-activation scores |

This operation is an **affine transformation**: a linear map ($XW$) followed by a translation ($+b$). Affine maps can rotate, scale, shear, and shift space—but they always send straight lines to straight lines. Without activation functions, stacking layers collapses into a single affine map (see *The Algebraic Collapse* below).

## Our Architecture: 784 → H → 10

The network has exactly **one hidden layer**:

```
Input (784)  →  Dense + ReLU  →  Hidden (H)  →  Dense + Softmax  →  Output (10)
```

### Layer 1 — Hidden Dense

$$Z_1 = X W_1 + b_1 \qquad W_1 \in \mathbb{R}^{784 \times H}$$

Followed by ReLU: $A_1 = \max(0, Z_1)$.

### Layer 2 — Output Dense

$$Z_2 = A_1 W_2 + b_2 \qquad W_2 \in \mathbb{R}^{H \times 10}$$

Followed by Softmax to produce class probabilities $A_2$.

### Parameter Count

| Component | Parameters |
|-----------|------------|
| $W_1, b_1$ | $784H + H$ |
| $W_2, b_2$ | $10H + 10$ |
| **Total** | $795H + 10$ |

Memory and compute scale **linearly with $H$**, dominated by the $784 \times H$ weight matrix $W_1$.

## Weight Initialization — He (Kaiming) Normal

ReLU zeroes out half the pre-activations on average. Standard Xavier initialization assumes symmetric activations; for ReLU, **He initialization** compensates for this halving:

$$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{n_{\text{in}}}}\right)$$

In code:

```python
self.w1 = np.random.randn(784, H) * np.sqrt(2 / 784)
self.w2 = np.random.randn(H, 10) * np.sqrt(2 / H)
```

Biases are initialized to zero, anchoring decision boundaries at the origin before training reshapes them.

## The Algebraic Collapse of Depth Without Activations

Let Layer 1 produce $Z_1 = X W_1 + b_1$ and Layer 2 consume it as $Z_2 = Z_1 W_2 + b_2$. Substituting:

$$Z_2 = (X W_1 + b_1) W_2 + b_2 = X \underbrace{(W_1 W_2)}_{W_{\text{eff}}} + \underbrace{(b_1 W_2 + b_2)}_{b_{\text{eff}}}$$

Two affine layers without activations collapse into one. This is why **activation functions are not optional**—they break the linear chain and allow the network to represent non-linear functions. The Universal Approximation Theorem for ReLU networks formalizes this: one hidden layer *with ReLU* is enough, given sufficient width.

## Geometric Intuition via SVD

Any weight matrix $W$ admits a singular value decomposition $W = U \Sigma V^T$. The orthogonal matrices $U$ and $V^T$ perform rotations; the diagonal matrix $\Sigma$ performs scaling along principal axes. A stack of affine layers without activations is just repeated rotate-scale-rotate operations—which collapses to a single affine map. ReLU folds the space at zero, breaking this collapse and enabling non-linear boundaries.
