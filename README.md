# Neural Networks for Predictive Maintenance

This project predicts machine failures on the AI4I 2020 Predictive Maintenance dataset with a small neural network. It uses an autoencoder and SHAP to show anomalies and explain predictions.

Mid-term project for the Neural Networks course, EADA-SKEMA Global BBA. Based on Matzka (2020), [Explainable Artificial Intelligence for Predictive Maintenance Applications](https://doi.org/10.1109/AI4I49448.2020.00023).

## Results

The final model is a multilayer perceptron with hidden layers of 64, 32 and 16 units and a decision threshold of 0.3026.

| Metric | MLP, 5-fold CV | MLP, test set | Paper, bagged trees (5-fold CV) |
| --- | --- | --- | --- |
| Recall | 89.9% ± 8.5 | 94.1% (48/51) | 86.7% |
| Precision | 27.1% ± 7.6 | 27.6% | 70.8% |
| PR-AUC | 0.758 ± 0.073 | 0.812 | not reported |
| Cost per 1,000 rows | 192.5 | 144.0 | 147.1 |

Cost = 30 × missed failures + false alarms, using the paper's 30:1 cost ratio. The paper's precision and cost are calculated from its confusion matrix.

The full write-up is in [reports/Final_Report.pdf](reports/Final_Report.pdf).

The MLP does not clearly beat the paper's bagged trees. It catches most failures, but about 3 in 4 alarms are false. Full metrics are in `reports/metrics.json`.

## Project structure

```text
data/raw/                       Original dataset (ai4i2020.csv)
data/processed/                 Train, validation and test files
notebooks/
  00_data_preprocessing.ipynb   Data checks, plots, features, split, scaling
  01_model_experiments.ipynb    Model comparison, threshold, autoencoder
  02_final_model.ipynb          Test results, cross-validation, SHAP
  03_optimizer_comparison.ipynb Comparison of five optimizers
src/member1/                    Preprocessing code
src/member2/                    Model, training and evaluation code
models/preprocessing_objects/   Fitted scaler
models/saved_models/            Trained model and its settings
reports/figures/                All plots
reports/metrics.json            Test and cross-validation metrics
reports/optimizer_results.json  Optimizer comparison results
reports/Final_Report.pdf        Full project report
requirements-lock.txt           Exact package versions used
```

## Setup

The project was built with Python 3.11.

```bash
git clone https://github.com/dariadanamihaelaniculescu/midtermAI-project.git
cd midtermAI-project
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the project

All outputs are already saved in the notebooks, so you can read them without running anything.

To run them again, keep this order:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/00_data_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_model_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_final_model.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_optimizer_comparison.ipynb
```

To run the tests: `python -m pytest src`

- Notebook 03 trains 45 networks to compare optimizers. It does not change the final model.
- Notebook 01 retrains the models and overwrites the saved model.
- Notebook 02 includes a SHAP step that can take more than 10 minutes on a CPU.
- No GPU is needed. TensorFlow may print CUDA warnings, which can be ignored.
- The saved model gives the same test results on other computers. Cross-validation retrains the model, so it can vary slightly. On a second computer, recall was 92.0%, precision 25.5% and PR-AUC 0.758.

## Method

- **Data:** 10,000 rows with 339 failures (3.39%), split 7,000/1,500/1,500 with stratification.
- **Leakage:** the failure mode columns (TWF, HDF, PWF, OSF, RNF) define the target, so they are never used as inputs.
- **Features:** five sensor readings, one-hot product type, temperature difference, power and strain.
- **Imbalance:** class weights, with no resampling.
- **Model choice:** mean validation PR-AUC over three random seeds.
- **Threshold:** lowest cost on the validation set.

## Limitations

- The dataset is synthetic, so results on real machines could be very different.
- The test set has only 51 failures.
- In 27 rows, the failure label disagrees with the failure modes. These rows were kept unchanged.
- The autoencoder is a weak detector (validation PR-AUC 0.13) and is used only for visualisation.

## Authors

Sai Aditya, Daria, Tala

## Dataset

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
