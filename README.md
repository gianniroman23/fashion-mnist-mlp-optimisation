# Fashion-MNIST Image Classification: MLP Optimisation

A Multilayer Perceptron (MLP) in PyTorch for classifying Fashion-MNIST clothing images, with a grid search over learning rate, batch size and dropout rate.

Model performance is analysed using validation accuracy, training and validation loss curves, hyperparameter visualisations and a confusion matrix.

## Key Results
| Model | Learning Rate | Batch Size | Dropout | Validation Accuracy |
|---|---|---|---|---|
| Baseline MLP | 0.01 | 64 | – | 86.66% |
| Best tuned MLP | 0.1 | 32 | 0.0 | **88.93%** |

- Learning rate had the strongest effect; smaller batches helped further, and dropout reduced accuracy for this small network.
- The tuned model converged faster with no strong evidence of overfitting (train–validation gap of 3.75 points).
- Most remaining errors were between visually similar classes: Shirt vs T-shirt/top and Pullover vs Coat.

## Model Structure
The baseline is an MLP with the architecture 784 → 128 → 64 → 10:
- a flattening input layer
- a fully connected hidden layer with 128 neurons and ReLU activation
- a fully connected hidden layer with 64 neurons and ReLU activation
- an output layer with 10 neurons, one per Fashion-MNIST class

The optimised model uses the same core structure with dropout added as a regularisation hyperparameter. Training uses cross-entropy loss and stochastic gradient descent.

## Hyperparameter Grid
- Learning rate: `0.001`, `0.01`, `0.1`
- Batch size: `32`, `64`
- Dropout rate: `0.0`, `0.2`, `0.5`

All 18 combinations are trained for 10 epochs and compared on validation accuracy.

## What the Notebook Covers
- Loads, scales and normalises the Fashion-MNIST data
- Splits the data into training and validation sets
- Defines and trains the baseline MLP
- Records training loss, validation loss and validation accuracy
- Trains and evaluates every hyperparameter combination
- Compares baseline and optimised loss curves
- Visualises the effect of each hyperparameter
- Generates a confusion matrix and analyses classification errors

## Requirements
- Python 3
- Jupyter Notebook or JupyterLab
- PyTorch, torchvision, NumPy, pandas, Matplotlib, scikit-learn

```bash
pip install -r requirements.txt
```

## Dataset Setup
The Fashion-MNIST dataset is not included in this repository.
- Create a `Fashion_MNIST` folder in the same directory as the notebook.
- Place `fashion-mnist_train.csv` (60,000 images) inside it.
- The data is split into 50,000 training and 10,000 validation samples using a fixed seed.

## Running the Notebook
1. Open `fashion_mnist_mlp.ipynb` in Jupyter Notebook or JupyterLab.
2. Restart the kernel and run all cells from top to bottom.

The full grid trains 18 networks for 10 epochs each, which may take several minutes depending on your hardware.

## Reproducibility
- A fixed random seed of `42` is used for all experiments.
- A seeded PyTorch generator is used for reproducible data shuffling.
- The same training/validation split and initialisation process are used for every configuration, so comparisons are consistent.

## Files
- `fashion_mnist_mlp.ipynb`: data processing, model, training, experiments and evaluation
- `requirements.txt`: Python dependencies

## References
- Matplotlib documentation. [matplotlib.pyplot.axhline](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.axhline.html)
- Matplotlib documentation. [matplotlib.pyplot.bar](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.bar.html)
- pandas documentation. [pandas.DataFrame.plot.bar](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.plot.bar.html)

## Author
Gianni Roman
