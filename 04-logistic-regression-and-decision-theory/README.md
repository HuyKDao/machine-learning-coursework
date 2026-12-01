# Logistic Regression from Scratch & Decision Theory

**Course:** CS 189, Introduction to Machine Learning (UC Berkeley, Spring 2025), Homework 4

**Question:** How do you train a logistic regression model yourself, and how should a classifier decide when some mistakes cost more than others?

## What I did
- **Decision theory with unequal costs:** computed the risk of a constant decision rule for a three-class problem with an asymmetric loss, then derived the Bayes-optimal rule that minimizes that risk.
- **Newton's method:** implemented Newton's method for logistic regression in NumPy (gradient plus Hessian updates) and traced how the weights and predicted probabilities change over iterations.
- **Logistic regression from scratch on wine data:** classified 5,000 wines from 12 chemical features (alcohol, acidity, sulfur dioxide and so on):
  - standardized the features, added an intercept and made a seeded 4,000/1,000 train/validation split;
  - wrote the L2-regularized cross-entropy cost and its gradient, and trained with three optimizers: **batch gradient descent**, **stochastic gradient descent**, and **SGD with a decaying step size**;
  - picked a step size and regularization strength for each (batch gradient descent used a step size of 1e-4 and λ = 0.05 for 5,000 iterations) and compared their cost curves over thousands of iterations.
- **Kaggle:** predictions from my batch gradient descent model scored **100% (1.000)** on the class Kaggle leaderboard.
- **Lasso and sparsity:** worked through the Bayesian (MAP) view of ℓ1-regularized least squares, compared when ℓ1 and ℓ2 penalties set a weight exactly to zero, and plotted contours of the ℓ0.5, ℓ1 and ℓ2 norms to show why ℓ1 penalties (Lasso) produce sparse weights.

## What I learned
- Batch gradient descent gives a smooth cost curve, while SGD is noisy but cheap per step, and a decaying step size helps it settle.
- Newton's method converges in very few steps but needs the Hessian, which gets expensive with many features.
- When errors have different costs, the best decision rule moves away from "pick the most likely class".

## Skills and tools
Logistic regression, cross-entropy loss, L2 regularization, gradient descent, stochastic gradient descent, learning-rate decay, Newton's method, feature standardization, Bayes risk and asymmetric loss, Lasso, MAP estimation, Lp norms and sparsity, Python, NumPy, SciPy, pandas, Matplotlib, Kaggle.
