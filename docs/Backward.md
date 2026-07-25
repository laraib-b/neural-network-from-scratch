# Back Propagation

Backpropagation is the application of the **multivariate chain rule** over a directed computational graph. During the forward pass, the network transforms inputs into predictions. During the backward pass, it routes the scalar loss gradient backward through each layer to compute how much every weight and bias contributed to the error.

This document derives every gradient formula used in our **784 → H → 10** network, with explicit shape annotations for batched NumPy operations.

---

## Computational Graph

```
X ──[W₁,b₁]──→ Z₁ ──[ReLU]──→ A₁ ──[W₂,b₂]──→ Z₂ ──[Softmax]──→ A₂ ──[CE Loss]──→ L
                                                                                      │
Backward:  dW₁,db₁  ←  dZ₁  ←  dA₁  ←  dW₂,db₂  ←  dZ₂  ←  dA₂  ←  dL            ┘
```

The backward pass walks this graph in reverse, caching forward values ($Z_1$, $A_1$, $A_2$) as needed.

---

## Step 1: The Terminal Gateway — Softmax + Cross-Entropy

The backward pass begins at the loss. We need $\partial L / \partial Z_2$ — the gradient of the loss with respect to the **raw logits** (pre-Softmax scores).

### The Loss

For one sample with one-hot target $y$ and Softmax output $a$:

$$L = -\sum_{k=1}^{K} y_k \log(a_k)$$

With mean reduction over a batch of $N$ samples:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log(a_{ik})$$

### Component A: Loss Gradient w.r.t. Predictions

$$\frac{\partial L}{\partial a_j} = -\frac{1}{N} \cdot \frac{y_j}{a_j}$$

### Component B: Softmax Jacobian

Softmax for class $j$:

$$a_j = \frac{e^{z_j}}{\sum_k e^{z_k}}$$

The partial derivative has two cases:

- When $i = j$: $\displaystyle\frac{\partial a_j}{\partial z_i} = a_j(1 - a_j)$
- When $i \neq j$: $\displaystyle\frac{\partial a_j}{\partial z_i} = -a_j a_i$

In matrix form: $\partial A / \partial Z = \text{diag}(a) - aa^T$.

### The Miracle of Cancellation

Applying the chain rule $\partial L / \partial z_j = \sum_i (\partial L / \partial a_i)(\partial a_i / \partial z_j)$ and expanding:

$$\frac{\partial L}{\partial z_j} = -\frac{1}{N}\left[\frac{y_j}{a_j} \cdot a_j(1-a_j) + \sum_{i \neq j} \frac{y_i}{a_i} \cdot (-a_j a_i)\right]$$

After algebraic simplification (the cross-terms cancel), this collapses to:

$$\boxed{\frac{\partial L}{\partial Z_2} = \frac{1}{N}(A_2 - Y)}$$

This is implemented directly as:

```python
dz2 = self.a2 - Y          # shape: (N, 10)
self.dw2 = self.a1.T @ dz2 / m   # shape: (H, 10)
self.db2 = np.sum(dz2, axis=0, keepdims=True) / m  # shape: (1, 10)
```

No separate Softmax backward function is needed. The loss and Softmax are fused into a single subtraction.

---

## Step 2: Output Dense Layer Gradients

The output layer computes $Z_2 = A_1 W_2 + b_2$.

### Weight Gradient

$$\frac{\partial L}{\partial W_2} = A_1^T \cdot \frac{\partial L}{\partial Z_2}$$

**Shape alignment:** $(H \times N) \cdot (N \times 10) = (H \times 10)$ ✓

The transpose of $A_1$ accumulates per-sample gradients across the batch into a single weight update.

### Bias Gradient

$$\frac{\partial L}{\partial b_2} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_{2}^{(i)}}$$

Summing across the batch dimension (axis 0), keeping dimensions for broadcasting.

### Upstream Gradient (to pass backward)

$$\frac{\partial L}{\partial A_1} = \frac{\partial L}{\partial Z_2} \cdot W_2^T$$

**Shape alignment:** $(N \times 10) \cdot (10 \times H) = (N \times H)$ ✓

```python
da1 = dz2 @ self.w2.T   # shape: (N, H)
```

Note: $dZ_2$ here is $(A_2 - Y)$ without the $1/N$ factor. The $1/N$ is applied when computing $dW_2$ and $db_2$. The upstream gradient $dA_1$ uses the unscaled $dZ_2$, but the subsequent $dW_1 = X^T \cdot dZ_1 / m$ applies the same $1/m$ scaling—so the math is consistent end-to-end.

---

## Step 3: ReLU Gating

The ReLU activation sits between the hidden and output dense layers. It acts as an array of parallel **binary valves**:

$$\frac{\partial L}{\partial Z_1} = \frac{\partial L}{\partial A_1} \odot \mathbb{1}[Z_1 > 0]$$

```
Incoming error (dA₁)
        │
   ┌────┴────┐
   ▼         ▼
 Z₁ > 0    Z₁ ≤ 0
 slope=1   slope=0
   │         │
 pass      block
```

```python
dz1 = da1 * relu_derivative(self.z1)   # element-wise, shape: (N, H)
```

Where `relu_derivative` returns 1.0 where $Z_1 > 0$ and 0.0 elsewhere. This is a **Hadamard product**—no matrix multiplication needed.

Neurons whose pre-activation was non-positive receive zero gradient and do not update their weights for that batch.

---

## Step 4: Hidden Dense Layer Gradients

The hidden layer computes $Z_1 = X W_1 + b_1$.

### Weight Gradient

$$\frac{\partial L}{\partial W_1} = X^T \cdot \frac{\partial L}{\partial Z_1}$$

**Shape alignment:** $(784 \times N) \cdot (N \times H) = (784 \times H)$ ✓

```python
self.dw1 = X.T @ dz1 / m   # shape: (784, H)
```

### Bias Gradient

$$\frac{\partial L}{\partial b_1} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_{1}^{(i)}}$$

```python
self.db1 = np.sum(dz1, axis=0, keepdims=True) / m   # shape: (1, H)
```

There is no layer upstream of the input, so the backward pass terminates here.

---

## Step 5: Parameter Update — Gradient Descent

After computing all gradients, parameters are updated:

$$W \leftarrow W - \eta \cdot dW$$
$$b \leftarrow b - \eta \cdot db$$

With learning rate $\eta = 0.01$:

```python
self.w1 -= self.learning_rate * self.dw1
self.b1 -= self.learning_rate * self.db1
self.w2 -= self.learning_rate * self.dw2
self.b2 -= self.learning_rate * self.db2
```

This completes one mini-batch update. The outer training loop repeats this for every mini-batch in every epoch.

---

## Complete Gradient Summary

| Variable | Formula | Shape |
|----------|---------|-------|
| $dZ_2$ | $A_2 - Y$ | $(N, 10)$ |
| $dW_2$ | $A_1^T \cdot dZ_2 \;/\; m$ | $(H, 10)$ |
| $db_2$ | $\sum dZ_2 \;/\; m$ | $(1, 10)$ |
| $dA_1$ | $dZ_2 \cdot W_2^T$ | $(N, H)$ |
| $dZ_1$ | $dA_1 \odot \mathbb{1}[Z_1 > 0]$ | $(N, H)$ |
| $dW_1$ | $X^T \cdot dZ_1 \;/\; m$ | $(784, H)$ |
| $db_1$ | $\sum dZ_1 \;/\; m$ | $(1, H)$ |

Here $m$ is the mini-batch size (typically 64) and $N = m$ during a batch update.

---

## Numerical Trace — Single Sample

To ground the abstractions, trace one sample with $H = 4$, true class $c = 7$ (so $y = [0,0,0,0,0,0,0,1,0,0]$).

**Forward cache (simplified):**

$$x = [0.5, 0.3, \ldots] \in \mathbb{R}^{784}, \quad z_1 \in \mathbb{R}^{4}, \quad a_1 = \max(0, z_1)$$
$$z_2 \in \mathbb{R}^{10}, \quad a_2 = \text{softmax}(z_2)$$

Suppose $a_2 = [0.05, 0.02, \ldots, 0.08, \ldots, 0.71, \ldots]$ with $a_{2,7} = 0.08$ (wrong—confident elsewhere).

**Backward:**

$$dZ_2 = a_2 - y \quad \Rightarrow \quad dZ_{2,7} = 0.08 - 1 = -0.92 \quad \text{(push logit for class 7 up)}$$

$$dW_2 = a_1^T \cdot dZ_2 \quad \text{(only active hidden neurons contribute)}$$

$$dA_1 = dZ_2 \cdot W_2^T \quad \text{(route error back to hidden layer)}$$

$$dZ_1 = dA_1 \odot [z_1 > 0] \quad \text{(shut valves for dead neurons)}$$

$$dW_1 = x^T \cdot dZ_1 \quad \text{(update input-to-hidden weights)}$$

The negative $dZ_{2,7}$ increases $z_{2,7}$ on the next forward pass, raising $a_{2,7}$ toward 1.0. This is gradient descent doing exactly what calculus predicts.

---

## Vectorization Constraint

Every operation above is a single NumPy call on entire matrices—no `for` loop over samples or neurons inside the forward or backward pass. The only loops in the training pipeline are:

1. **Epoch loop** — repeat training passes over the dataset
2. **Mini-batch loop** — partition the shuffled dataset into chunks of size 64

This satisfies the assignment's vectorization mandate: all tensor transformations across batch and layer dimensions use vectorized matrix operations.
