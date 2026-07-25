# Dataset

## Fashion-MNIST

This project uses **Fashion-MNIST**, a drop-in replacement for the original MNIST handwritten-digit dataset. Instead of digits 0–9, Fashion-MNIST contains 10 classes of clothing and accessories:

| Label | Class |
|-------|-------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

Each example is a **28×28 grayscale image** (784 pixels) with a single integer label in $\{0, \ldots, 9\}$.

### Splits

| Split | Samples |
|-------|---------|
| Training | 60,000 |
| Test | 10,000 |

The dataset is structurally identical to MNIST: same image dimensions, same number of classes, same train/test split sizes. This makes it a direct testbed for the Universal Approximation Theorem on a real visual classification task without changing the network's input or output geometry.

## Preprocessing Pipeline

All preprocessing is performed with NumPy only.

### 1. Flattening

Each $28 \times 28$ image is reshaped into a row vector of length 784:

$$X \in \mathbb{R}^{N \times 784}$$

where $N$ is the number of samples.

### 2. Normalization

Pixel values (originally integers in $\{0, \ldots, 255\}$) are cast to `float32` and scaled:

$$x_{ij} \leftarrow \frac{x_{ij}}{255.0}$$

This maps all inputs into $[0, 1]$, stabilizing gradient magnitudes during training and preventing large dot-product values from saturating activations.

### 3. One-Hot Encoding

Integer labels $y \in \{0, \ldots, 9\}$ are converted to one-hot vectors $Y \in \mathbb{R}^{N \times 10}$:

$$Y_{ik} = \begin{cases} 1 & \text{if } y_i = k \\ 0 & \text{otherwise} \end{cases}$$

Implementation uses vectorized fancy indexing—no per-sample loop:

```python
one_hot = np.zeros((len(y), num_classes))
one_hot[np.arange(len(y)), y] = 1
```

One-hot encoding is required because the output layer uses **Softmax** with **Categorical Cross-Entropy**, which expects a probability distribution over $K$ classes as both prediction and target.

## Why Fashion-MNIST for This Project

Fashion-MNIST is harder than digit MNIST: classes share visual structure (shirts vs. coats vs. pullovers), boundaries are fuzzier, and a linear classifier achieves only ~84% accuracy. A single hidden layer with ReLU must learn non-linear decision boundaries in 784-dimensional space—exactly the regime where the UAT says sufficient width should help.

The dataset is also clean: no missing values, fixed size, balanced classes, and a standard benchmark. That lets us isolate the effect of **hidden layer width** without confounding factors from data engineering.
