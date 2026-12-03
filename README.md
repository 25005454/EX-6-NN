<H3>ENTER YOUR NAME:E.Vamsi Krishna</H3>
<H3>ENTER YOUR REGISTER NO.212225230065</H3>
<H3>EX. NO.6</H3>
<H3>DATE:03/12/2026</H3>
<H1 ALIGN =CENTER>Breast Cancer Prediction Using MLP</H1>
<H3>Aim:</H3>
To construct and train a Multi-Layer Perceptron (MLP) neural network using Python to predict breast cancer as malignant or benign.







<H3>ALGORITHM:</H3>

Step 1: Import the required libraries: NumPy, Pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, classification_report, confusion_matrix, and matplotlib.pyplot.

Step 2: Load the Breast Cancer Wisconsin dataset using the load_breast_cancer() function from sklearn.datasets.

Step 3: Separate the features and labels from the dataset. Store the input features in X and output labels in y.

Step 4: Split the dataset into training and testing sets using train_test_split().

Step 5: Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.

Step 6: Create an MLPClassifier model with suitable architecture and hyperparameters, such as hidden_layer_sizes, activation, max_iter, and random_state.

Step 7: Train the MLP model using mlp.fit(X_train, y_train). The model adjusts its weights and biases to minimize the training loss.

Step 8: Make predictions on the testing dataset using mlp.predict(X_test).

Step 9: Evaluate the model's accuracy using accuracy_score().

Step 10: Print the accuracy, confusion matrix, and classification report.

Step 11: Plot the training loss convergence using plt.plot() and plt.show().
<H3>PROGRAM:</H3>

Insert  your code here
```


import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the Breast Cancer dataset
cancer = load_breast_cancer()
data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
data['target'] = cancer.target

# Separate features and labels
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalize the feature data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create and train MLP model
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    alpha=0.001,
    max_iter=2000,
    early_stopping=True,
    random_state=42
)

mlp.fit(X_train, y_train)

# Training loss
training_loss = mlp.loss_curve_

# Make predictions
y_pred = mlp.predict(X_test)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

# Plot training loss convergence
plt.plot(training_loss)
plt.title("MLP Training Loss Convergence")
plt.xlabel("Iteration")
plt.ylabel("Training Loss")
plt.grid()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# Classification Report
classification_rep = classification_report(
    y_test, y_pred, target_names=cancer.target_names
)
print("\nClassification Report:")
print(classification_rep)


```

<H3>OUTPUT:</H3>

Show your code here
<img width="1047" height="750" alt="image" src="https://github.com/user-attachments/assets/379e0988-52f8-43d1-9496-3e9c724a10f4" />



<H3>Result:</H3>
Thus, a Multi-Layer Perceptron (MLP) neural network was successfully constructed and trained using the Breast Cancer Wisconsin dataset to classify breast cancer into malignant and benign categories. The model's performance was evaluated using accuracy, confusion matrix, classification report, and training loss convergence.
