# Program 7: CNN with LeakyReLU hidden layer and sigmoid output on MNIST
import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, LeakyReLU
from keras.metrics import CategoricalAccuracy
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# 1. Load MNIST
(train_X, train_Y), (test_X, test_Y) = mnist.load_data()

# 2. Preprocess
train_X = train_X.reshape(-1, 28, 28, 1).astype('float32') / 255
test_X = test_X.reshape(-1, 28, 28, 1).astype('float32') / 255
train_Y = to_categorical(train_Y, 10)
test_Y = to_categorical(test_Y, 10)
train_X, valid_X, train_Y, valid_Y = train_test_split(
    train_X, train_Y, test_size=0.2, random_state=13)

# 3. Design CNN (convolution + LeakyReLU, then sigmoid output)
model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3, 3), padding='same'),
    LeakyReLU(negative_slope=0.1),   # on older Keras (<3.0) use alpha=0.1
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128),
    LeakyReLU(negative_slope=0.1),
    Dense(10, activation='sigmoid')
])
model.summary()

# 4. Compile and train
# With a 10-unit output and binary_crossentropy, the plain 'accuracy' metric becomes
# per-element binary accuracy, which overstates performance (predicting all zeros
# already scores 90%). CategoricalAccuracy checks that the correct digit is the top
# prediction, which is the real accuracy. It is named 'accuracy' so plots still work.
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=[CategoricalAccuracy(name='accuracy')])
history = model.fit(train_X, train_Y, batch_size=64, epochs=3,
                    validation_data=(valid_X, valid_Y))

# 5. Evaluate
test_loss, test_acc = model.evaluate(test_X, test_Y)
print("Test Accuracy:", test_acc)

# 6. Accuracy plot
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# 7. Loss plot
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
