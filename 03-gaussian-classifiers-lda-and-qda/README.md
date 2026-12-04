# Gaussian Classifiers: LDA and QDA

**Course:** CS 189, Introduction to Machine Learning (UC Berkeley, Spring 2025), Homework 3

**Question:** If you model each class as a Gaussian, how well can you classify digits and spam, and when does a simpler model beat a more flexible one?

## What I did
- **Bayes decision rule:** derived the optimal decision boundary and the Bayes error for two Gaussian classes.
- **Risk, estimation and covariance theory:** worked through classification risk with a "doubt" (reject) option, whether maximum likelihood estimators are biased, and singular covariance matrices.
- **Visualizing Gaussians:** plotted isocontours of 2D normal distributions and of differences between two Gaussians (SciPy, Matplotlib).
- **Covariance and eigenvectors:** simulated correlated data, computed its sample covariance, plotted the eigenvectors over the data, and rotated the data onto those directions (the core step of PCA).
- **LDA and QDA from scratch:** implemented both classifiers in NumPy and SciPy for MNIST digits and spam emails:
  - normalized the images, estimated each class's mean and covariance, and visualized one digit's covariance matrix (neighboring pixels are strongly correlated);
  - used a pooled covariance for LDA and per-class covariances for QDA, scoring with Gaussian log-likelihoods;
  - plotted validation error from 100 to 50,000 training images, overall and for each digit.
- **Kaggle:** my LDA model scored **86.3%** on MNIST and my QDA model **76.0%** on spam on the class Kaggle leaderboards.

## What I learned
- LDA beat QDA with less data: QDA estimates a full covariance matrix per class, so it overfits until it has many examples.
- Some digits are much easier to classify than others, so per-class error is worth checking, not just the overall number.
- A covariance matrix's eigenvectors show the directions the data varies most, which is what PCA builds on.

## Skills and tools
Gaussian discriminant analysis (LDA, QDA), Bayes decision theory, maximum likelihood estimation of means and covariances, estimator bias, multivariate normal distributions, eigendecomposition, data normalization, learning curves, per-class error analysis, Python, NumPy, SciPy, pandas, Matplotlib, Kaggle.
