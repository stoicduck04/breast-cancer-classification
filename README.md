# Breast Cancer Classification with Neural Networks

A comparison of machine learning models for classifying breast tumours as benign or malignant, using the Wisconsin Breast Cancer dataset. The project benchmarks a Neural Network and a deeper Neural Network (with dropout regularisation) against traditional ML baselines (Decision Tree, Logistic Regression, MLP), evaluated using both a percentage-split and 10-fold cross-validation.

## Results

| Model | Test Accuracy |
|---|---|
| Neural Network | 98.25% |
| Deep Neural Network (with dropout) | 96.36% |
| MLP (best traditional baseline) | 97.66% |

The standard Neural Network achieved the highest test accuracy, outperforming both the deeper architecture and traditional ML baselines.

## Approach

- **Data preprocessing:** label encoding (Malignant/Benign → 1/0), feature standardisation using `StandardScaler`, 80/20 train-test split
- **Neural Network:** 3-layer architecture (32 → 16 → 1), ReLU activations, sigmoid output, Adam optimiser
- **Deep Neural Network:** 4-layer architecture (128 → 64 → 32 → 1) with dropout (0.2) after the first two layers for regularisation
- **Evaluation:** confusion matrix, classification report (precision/recall/F1), training/validation accuracy and loss curves, training time comparison

## Tech Stack

Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

## Files

- `neural_network.py` — standard neural network implementation and evaluation
- `deep_neural_network.py` — deeper network with dropout regularisation
- `breast_cancer.csv` — Wisconsin Breast Cancer dataset

## Running the Project

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
python neural_network.py
python deep_neural_network.py
```
