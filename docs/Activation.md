# Activation

Activation functions introduce **non-linearity** into an otherwise linear chain of affine transformations. Without them, no matter how many layers we stack, the network remains a single linear map and cannot separate non-linearly separable data.

This project uses two activation functions: **ReLU** in the hidden layer and **Softmax** at the output.

---

## ReLU — Rectified Linear Unit

The hidden layer applies ReLU element-wise to the pre-activation scores:

$$f(z) = \max(0, z)$$

```python
def relu(Z):
    return np.maximum(0, Z)
```

### What ReLU Does Geometrically

ReLU acts as a **half-space gate**. For each neuron, every input point where the affine score $z \leq 0$ is clamped to zero; positive scores pass through unchanged. This "folds" the input space at the neuron's decision hyperplane ($z = 0$), creating piecewise-linear boundaries that can combine to approximate complex functions.

### Derivative

ReLU is not differentiable at $z = 0$, but we use the subgradient convention:

- When $z > 0$: $\displaystyle\frac{\partial f}{\partial z} = 1$
- When $z \leq 0$: $\displaystyle\frac{\partial f}{\partial z} = 0$

```python
def relu_derivative(Z):
    return (Z > 0).astype(float)
```

During backpropagation, this becomes a **binary mask** that gates which error signals flow backward through each neuron.

### The Dying ReLU Problem

If a neuron's weights are initialized such that every input in the batch produces $z \leq 0$, the ReLU output is permanently zero, the mask is permanently zero, and gradients for that neuron's weights never update. The neuron is "dead." He initialization mitigates this by keeping initial pre-activations in a reasonable range.

---

## Softmax — Multiclass Output Normalization

The output layer converts raw scores (logits) $Z_2 \in \mathbb{R}^{N \times 10}$ into a valid **probability distribution** over 10 classes:

$$\text{softmax}(z_j) = \frac{e^{z_j}}{\sum_{k=1}^{10} e^{z_k}}$$

### Numerical Stability

Computing $e^{z_j}$ directly overflows for large positive $z_j$. We subtract the row-wise maximum before exponentiating:

$$z'_j = z_j - \max_k(z_k)$$

This does not change the softmax output (the max cancels in numerator and denominator) but keeps exponentials bounded.

```python
def softmax(Z):
    shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)
```

### Properties

- Each row of the output sums to 1: $\sum_j a_j = 1$
- All outputs are positive: $a_j \in (0, 1)$
- The class with the largest logit receives the highest probability
- Softmax is **invariant to adding a constant** to all logits (hence the max-shift trick)

### Why Softmax at the Output

Fashion-MNIST is a **10-class classification** problem. The network must output a distribution over 10 mutually exclusive classes. Softmax enforces this constraint structurally, pairing naturally with Categorical Cross-Entropy loss (see `Loss.md`).

Unlike ReLU, we do not apply a separate backward function for Softmax in code. Instead, we exploit the **Softmax + Cross-Entropy gradient shortcut** (derived in `Backward.md`), which collapses the combined derivative to the elegant form $A_2 - Y$.
