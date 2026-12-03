# Support Vector Machines for Digit and Spam Classification

**Course:** CS 189, Introduction to Machine Learning (UC Berkeley, Spring 2025), Homework 1

**Question:** How do you train, tune and validate a classifier properly, and how much does feature engineering matter?

## What I did
- **Data pipeline:** wrote my own loading, shuffling and train/validation split code for three datasets (a toy set, MNIST handwritten digits, and a spam email set), plus a vectorized accuracy metric.
- **SVM theory:** worked through the hard-margin SVM and its dual, why it's a convex problem, and which points become support vectors, then plotted a decision boundary and its margins on toy data.
- **Learning curves:** trained linear SVMs (scikit-learn) on growing training sets (100 to 10,000 digits, and 100 emails up to the full 3,337-email training set) and plotted training vs. validation accuracy to see where more data stops helping.
- **Hyperparameter tuning:** searched eight values of the regularization parameter C, from 10⁻⁸ to 100. On MNIST the best C reached **93.0% validation accuracy**.
- **5-fold cross-validation:** wrote k-fold cross-validation from scratch to tune C on the spam data, where the best setting averaged **80.5% accuracy** across folds.
- **Feature engineering:** added and removed word-frequency and special-character features in the spam featurizer, reusing ideas from my Data 100 spam project, and checked each change with cross-validation.
- **Kaggle:** my MNIST model scored **92.2%** on the class Kaggle leaderboard and my spam model **77.7%**.

## What I learned
- Validation, not training accuracy, decides model choices: training accuracy hit 100% while validation stayed lower, a clear sign of overfitting.
- Regularization strength can swing accuracy a lot, so it has to be tuned on held-out data.
- For text, feature choice matters: special characters turned out to be strong spam signals, while redundant word features led to overfitting.

## Skills and tools
Support vector machines, train/validation splitting, learning curves, hyperparameter tuning, k-fold cross-validation, feature engineering for text, overfitting diagnosis, Python, NumPy, scikit-learn, pandas, Matplotlib, Kaggle.
