# ANN_Regression_powerplant
An Artificial Neural Network (ANN) regression project using PyTorch to predict power plant energy output (PE) based on ambient temperature, exhaust vacuum, ambient pressure, and relative humidity. The model uses data preprocessing, feature scaling, neural network training, and performance evaluation with MSE and R² score.

The project uses powerplant_data.csv and follows these steps:
1. Load the dataset with pandas and inspect its contents and missing values.
2. Separate the four input features (AT, V, AP, RH) from the target (PE).
3. Split the data into training and test sets (80% / 20%) using random_state=42.
4. Standardize the input features with StandardScaler.
5. Convert the processed data to PyTorch tensors and create data loaders with a batch size of 32.
6. Train a feed-forward ANN for 100 epochs using the Adam optimizer and mean squared error (MSE) loss.
7. Save the model weights with the lowest recorded validation loss to best_model.pt.
8. Evaluate the loaded model using training and test MSE, and calculate the test-set R² score.
Model Architecture
The network is a fully connected feed-forward neural network:
- Input layer: number of neurons matches the four input features.
- Hidden layer 1: 6 neurons with ReLU activation.
- Hidden layer 2: 6 neurons with ReLU activation.
- Output layer: 1 neuron for the predicted energy output (PE).
Requirements
Install the Python packages used by the notebook:
pip install numpy pandas scikit-learn matplotlib torch jupyter
Project Files
.
├── ANN_Regression.ipynb
├── powerplant_data.csv
├── best_model.pt          # created when the notebook is run
└── README.md
Place powerplant_data.csv in the notebook's working directory before running the notebook.
How to Run
1. Clone or download this project.
2. Ensure ANN_Regression.ipynb and powerplant_data.csv are in the same working directory.
3. Install the required packages.
4. Start Jupyter Notebook:
   jupyter notebook
5. Open ANN_Regression.ipynb and run the cells in order.
After training, the notebook writes the selected model weights to best_model.pt and prints the training and test MSE along with the test R² score.
Evaluation
The notebook reports:
- Training MSE — mean squared error on the training data.
- Testing MSE — mean squared error on the held-out test data.
- R² score — coefficient of determination on the test data, displayed as a percentage.
Note
In the current notebook, the test data loader is also used to calculate validation loss during training and select best_model.pt. For a more rigorous final evaluation, consider splitting the data into separate training, validation, and test sets, and use the test set only for the final evaluation.
