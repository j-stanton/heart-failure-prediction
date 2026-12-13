# Heart disease prediction with PyTorch

A small neural network that predicts whether a patient has heart disease from 11 clinical features, like age, cholesterol, chest pain type and resting ECG.

## The data

`heart.csv` has 918 patients. About 55% have heart disease. `CODE/exploration.ipynb` digs into it first, and a few things stood out:

- exercise-induced angina and a flat ST slope are strongly linked to heart disease
- the dataset is about 80% male
- some cholesterol and blood pressure readings are zero, which probably means missing data

## The model

- Categorical features one-hot encoded, numeric features standardised
- 60/20/20 train, validation and test split
- A 16 → 8 → 1 feed-forward network with ReLU, dropout and a sigmoid output
- Trained with binary cross-entropy and Adam (learning rate 0.001) for 50 epochs

## Tuning

Separate experiments cover batch size (1 to 128), number of epochs (1 to 70) and learning rate. The loss curves for each run are in `GRAPHS/`, along with the confusion matrix.

Run `model-graphs.py` to see test accuracy, precision, recall and F1.

## Files

| File | What it does |
|---|---|
| `CODE/Model.py` | The main model |
| `CODE/model-graphs.py` | Main model plus precision, recall, F1 and a confusion matrix |
| `CODE/model-batchSize.py` | Batch size experiments |
| `CODE/model-learningRate.py` | Learning rate experiments |
| `CODE/exploration.ipynb` | Data exploration |
| `GRAPHS/` | Loss curves and the confusion matrix |

## Running it

```bash
pip install pandas torch scikit-learn matplotlib
cd CODE
python Model.py
```

Built with PyTorch, pandas and scikit-learn.
