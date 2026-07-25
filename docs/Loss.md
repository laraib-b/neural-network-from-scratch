# Loss

After the forward pass produces predictions, we need a scalar measure of how wrong the network is. This **loss function** quantifies the gap between predicted probabilities and true labels. Minimizing loss via gradient descent is how the network learns.

## Why Not Mean Squared Error?

Mean Squared Error (MSE) squares the difference between predictions and targets:

$$L_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} \| \hat{y}_i - y_i \|^2$$

MSE is natural for regression but a poor choice for classification because:

1. **No probabilistic interpretation** — MSE treats class labels as real numbers, not distributions.
2. **Weak gradients for confident wrong predictions** — If the network outputs 0.01 for the correct class, MSE gradient is small even though the prediction is terrible.
3. **Mismatch with Softmax** — MSE + Softmax does not yield a clean gradient; the Softmax + Cross-Entropy pairing does.

## Categorical Cross-Entropy

For $K$ classes with one-hot targets, the **Categorical Cross-Entropy** loss for a single sample is:

$$L_i = -\sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})$$

Since $y$ is one-hot, only the true class $c$ contributes:

$$L_i = -\log(\hat{y}_{i,c})$$

For a batch of $N$ samples, we take the mean:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})$$

### Implementation

```python
def cross_entropy_loss(y_true, y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    return loss
```

The `epsilon` clip prevents $\log(0)$ when the network assigns near-zero probability to the correct class.

### Information-Theoretic Interpretation

Cross-entropy measures the **surprise** of observing the true distribution when we believed the predicted distribution. Shannon's insight (1948) was that information content is $I(x) = -\log p(x)$: rare events carry more information. If our predicted probability for the true class is low, the surprise—and therefore the loss—is high. If the prediction is perfect ($\hat{y}_c = 1$), the loss is zero.

### Connection to Maximum Likelihood

Minimizing cross-entropy is equivalent to **Maximum Likelihood Estimation** under a categorical (multinomial) model. We assume each label is drawn from a categorical distribution parameterized by the network's Softmax output. Taking the negative log-likelihood of the observed labels yields exactly the cross-entropy loss.

## The Softmax + Cross-Entropy Partnership

Used together, Softmax and Categorical Cross-Entropy produce a remarkably clean gradient at the output layer:

$$\frac{\partial L}{\partial Z_2} = \frac{1}{N}(A_2 - Y)$$

This is derived step-by-step in `Backward.md`. The key insight: the messy Softmax Jacobian and the logarithmic loss derivative **cancel each other out**, leaving a simple prediction error. This is why virtually all multiclass classifiers pair Softmax with Cross-Entropy rather than using them separately.

## Loss Values During Training

Across our width-scaling experiments (20 epochs, $\eta = 0.01$), final training loss at $H = 1024$ reaches approximately **0.33**, down from ~0.64 at epoch 1. Loss decreases monotonically in early epochs and stabilizes, indicating the network is converging—though not to zero, which would imply overfitting to the training set.
