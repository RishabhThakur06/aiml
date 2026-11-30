# Program 6: Keras neural network on Pima Indians Diabetes dataset
# Network: 1 hidden layer (ReLU) + 1 output layer (sigmoid)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras import models
from keras.layers import Input, Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# i) Load dataset
# If your file has NO header row, use: pd.read_excel(path, header=None)
dataframe = pd.read_excel('/content/pima-indians-diabetes.xlsx')
print(dataframe.head())
print(dataframe.shape)

# Split into input (8 features) and output (class label)
X = dataframe.iloc[:, :8].values
y = dataframe.iloc[:, 8].values

features_train, features_test, target_train, target_test = train_test_split(
    X, y, test_size=0.33, random_state=0)

# Scale the features (fit on training data only).
# Without scaling, large-valued columns (glucose, insulin) make training unstable.
scaler = StandardScaler()
features_train = scaler.fit_transform(features_train)
features_test = scaler.transform(features_test)

# ii) Design the network: one hidden layer + one output layer
network = models.Sequential()
network.add(Input(shape=(features_train.shape[1],)))
network.add(Dense(units=12, activation="relu"))      # hidden layer (ReLU)
network.add(Dense(units=1, activation="sigmoid"))    # output layer (sigmoid)
network.summary()

# iii) Compile and train
network.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
history = network.fit(features_train, target_train, epochs=100, batch_size=16,
                      verbose=1, validation_data=(features_test, target_test))

# Loss plot
training_loss = history.history["loss"]
test_loss = history.history["val_loss"]
epoch_count = range(1, len(training_loss) + 1)
plt.plot(epoch_count, training_loss, "r--")
plt.plot(epoch_count, test_loss, "b-")
plt.legend(["Training Loss", "Test Loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# Accuracy plot
plt.plot(epoch_count, history.history["accuracy"], "r--")
plt.plot(epoch_count, history.history["val_accuracy"], "b-")
plt.legend(["Training Accuracy", "Test Accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy Score")
plt.show()

# iv) Evaluate
_, train_acc = network.evaluate(features_train, target_train, verbose=0)
_, test_acc = network.evaluate(features_test, target_test, verbose=0)
print('Train Accuracy: %.2f' % (train_acc * 100))
print('Test Accuracy: %.2f' % (test_acc * 100))

# v) Predictions for 10 samples
probs = network.predict(features_test[:10])
print("\nSample\tProbability\tPredicted\tActual")
for i in range(10):
    pred_class = int(probs[i][0] > 0.5)
    print(f"{i}\t{probs[i][0]:.4f}\t\t{pred_class}\t\t{int(target_test[i])}")
