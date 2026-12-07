# Model Development Report: Neural Network for Predictive Maintenance

**Project:** Explainable AI for Predictive Maintenance Applications  
**Author:** Member 2  
**Date:** December 2026  
**Status:** In Development

---

## 1. Objective

The goal of this component is to develop an Artificial Neural Network (ANN) that predicts whether a manufacturing machine will experience a failure, based on its operational sensor measurements.

This model serves as the predictive core of a larger system that also includes Explainable AI analysis (SHAP) and an interactive dashboard (Streamlit), developed by Member 3.

## 2. Problem Statement

Manufacturing downtime from unexpected machine failures is costly and potentially dangerous. If we can predict failures before they happen, maintenance teams can intervene proactively.

This is a **binary classification** problem:

| Label | Meaning |
|-------|---------|
| 0 | No machine failure |
| 1 | Machine failure |

The dataset is **highly imbalanced**: machine failures are rare events. This imbalance has significant implications for how we train, evaluate, and tune the model.

## 3. Dataset

We use the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

The dataset contains 10,000 observations of machine operating conditions, including:

- **Air temperature [K]**: ambient air temperature
- **Process temperature [K]**: temperature during the manufacturing process
- **Rotational speed [rpm]**: speed of the machine's rotating components
- **Torque [Nm]**: rotational force applied
- **Tool wear [min]**: cumulative wear on the cutting tool
- **Type**: machine quality type (H, M, L)

**Target variable:** `Machine failure` (binary: 0 or 1)

### Columns Excluded from Prediction

The following failure-mode columns are **excluded** from the input features because they represent the breakdown of *how* a failure occurred, which constitutes target leakage:

- `TWF` (Tool Wear Failure)
- `HDF` (Heat Dissipation Failure)
- `PWF` (Power Failure)
- `OSF` (Overstrain Failure)
- `RNF` (Random Failure)

Additionally, identifier columns (`UDI`, `Product ID`) are excluded because they carry no predictive information.

## 4. Model Architecture

We use a feedforward Artificial Neural Network (ANN) implemented in TensorFlow/Keras.

### What is an ANN?

An Artificial Neural Network is a computational model inspired by biological neurons. It consists of layers of interconnected nodes ("neurons") that learn to map input features to output predictions through training.

### Architecture

| Layer | Neurons | Activation | Purpose |
|-------|---------|------------|---------|
| Input | Matches feature count | — | Receives the scaled sensor measurements |
| Hidden 1 | 32 | ReLU | Learns non-linear patterns in the data |
| Hidden 2 | 16 | ReLU | Learns higher-level feature combinations |
| Output | 1 | Sigmoid | Outputs a probability between 0 and 1 |

### Activation Functions

- **ReLU (Rectified Linear Unit)**: outputs the input if positive, zero otherwise. It helps the network learn non-linear relationships without the vanishing gradient problem.
- **Sigmoid**: maps the output to a probability between 0 and 1, which we interpret as the likelihood of machine failure.

### Loss Function

**Binary cross-entropy**: the standard loss function for binary classification. It penalizes confident incorrect predictions more heavily than uncertain ones.

### Optimizer

**Adam (Adaptive Moment Estimation)**: an optimizer that adjusts the learning rate for each parameter individually, combining the benefits of momentum and RMSProp. It generally converges faster and more reliably than basic gradient descent.

Initial learning rate: 0.001

## 5. Training Methodology

### Train/Test Split

The data is split by Member 1 into training and test sets. The test set is held out and used **only once** for final evaluation.

### Validation Strategy

During training, 20% of the training data is used as a validation set to monitor for overfitting and to trigger early stopping. The test set is never used for model selection or tuning.

### Early Stopping

Training stops automatically if the validation loss does not improve for a configured number of consecutive epochs (patience). When early stopping triggers, the model weights are restored to the epoch with the best validation performance.

This prevents overfitting: the model stops learning before it starts memorizing the training data.

### Reproducibility

Random seeds are set for Python, NumPy, and TensorFlow to ensure that experiments can be reproduced.

## 6. Class Imbalance Strategy

Machine failures represent a small fraction of observations. A model that always predicts "no failure" would achieve high accuracy but would be useless for maintenance planning.

### Approach: Class Weights

We assign higher weight to the minority class (failure) during training. This tells the loss function to penalize misclassifying a failure more heavily than misclassifying a non-failure.

The weights are computed inversely proportional to class frequencies in the training data.

### Why Not SMOTE?

Synthetic Minority Oversampling Technique (SMOTE) generates synthetic examples of the minority class. While it can be effective, it also introduces synthetic data points that may not reflect real failure patterns. We start with class weights as a simpler approach and may experiment with SMOTE later if needed.

If SMOTE is used, it must only be applied to the **training data**, never to validation or test data.

## 7. Evaluation Metrics

Because of the class imbalance, we use multiple metrics:

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| **Accuracy** | Overall correct predictions | Misleading when classes are imbalanced |
| **Precision** | Of predicted failures, how many were real? | High precision means fewer false alarms |
| **Recall (Sensitivity)** | Of actual failures, how many did we catch? | High recall means fewer missed failures |
| **F1-score** | Harmonic mean of precision and recall | Balances both concerns |
| **ROC-AUC** | Model's discrimination ability across thresholds | Overall ranking quality |
| **PR-AUC (Average Precision)** | Precision-recall trade-off summary | More informative than ROC-AUC for imbalanced data |
| **Confusion Matrix** | Detailed breakdown of predictions | Shows exactly where errors occur |

### Decision Threshold

The default threshold for converting probabilities to class predictions is 0.5, but for imbalanced problems, a lower threshold may improve recall at some cost to precision. Threshold tuning is performed using **validation data only**.

## 8. Baseline Comparison

We compare the ANN against **Logistic Regression** (scikit-learn) to establish whether the neural network provides a meaningful improvement over a simpler model.

Logistic Regression:
- Uses `class_weight='balanced'` to handle imbalance
- Same training/test split as the ANN
- Same evaluation metrics

If the ANN does not substantially outperform Logistic Regression, the simpler model may be preferred for interpretability.

## 9. Explainability Integration

Member 3 is responsible for SHAP (SHapley Additive exPlanations) analysis and the Streamlit dashboard.

### What Member 2 Provides to Member 3

1. **Trained model file**: `models/saved_models/final_ann.keras`
2. **Model configuration**: `models/saved_models/model_config.json` (includes feature names, architecture, threshold)
3. **Prediction function**: `src.member2.predict.predict_single()` returns failure probability and predicted class
4. **Batch prediction**: `src.member2.predict.predict_batch()` for processing multiple samples
5. **Probability output**: the model's `.predict()` method returns probabilities directly, which SHAP needs to compute feature importance

### How SHAP Works with Our Model

SHAP creates a wrapper around the model's prediction function. For each prediction, SHAP calculates how much each input feature contributed to pushing the prediction away from the average. This requires:
- Access to the model's probability output (not just the binary prediction)
- The feature names in the correct order
- A background dataset (typically a sample of the training data)

## 10. Limitations

1. **Dataset size**: 10,000 observations is relatively small for deep learning. The ANN architecture is intentionally kept simple to avoid overfitting.
2. **Class imbalance**: even with class weights, the model may struggle to learn reliable patterns from the small number of failure examples.
3. **Feature engineering**: we use the features as provided by Member 1's preprocessing pipeline. Additional domain-specific feature engineering could improve performance.
4. **Generalization**: the model is trained on simulated/synthetic sensor data from one dataset. Real-world deployment would require validation on actual production data.
5. **Threshold sensitivity**: the optimal classification threshold depends on the operational context (cost of false alarms vs. missed failures) and should be set in consultation with domain experts.

## 11. Results

### ANN Performance

| Metric | Value |
|--------|-------|
| Accuracy | [To be completed] |
| Precision | [To be completed] |
| Recall | [To be completed] |
| F1-score | [To be completed] |
| ROC-AUC | [To be completed] |
| PR-AUC | [To be completed] |

### Logistic Regression Baseline

| Metric | Value |
|--------|-------|
| Accuracy | [To be completed] |
| Precision | [To be completed] |
| Recall | [To be completed] |
| F1-score | [To be completed] |
| ROC-AUC | [To be completed] |
| PR-AUC | [To be completed] |

### Comparison Summary

[To be completed after training with real data from Member 1]

### Confusion Matrix

[To be completed — see `results/plots/final_confusion_matrix.png`]

### Training Curves

[To be completed — see `results/plots/final_loss.png` and `results/plots/final_accuracy.png`]

---

## References

- AI4I 2020 Predictive Maintenance Dataset: UCI Machine Learning Repository
- Keras Documentation: https://keras.io/
- SHAP Documentation: https://shap.readthedocs.io/
