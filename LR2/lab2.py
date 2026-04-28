import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 

import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn import model_selection
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt 

seed=85858756

dataframe = pd.read_csv("sonar.all-data", header=None)
print(dataframe)
dataset = dataframe.values
X = dataset[:,0:60].astype(float)
Y = dataset[:,60]
encoded_Y = LabelEncoder().fit_transform(Y)

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, encoded_Y, test_size=0.1,random_state=seed,stratify=encoded_Y)

pca=PCA(n_components=30).fit(X_train)
X_train=pca.transform(X_train)
X_test=pca.transform(X_test)

tf.keras.utils.set_random_seed(seed)
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Input(shape=(30,)))
model.add(tf.keras.layers.Dense(30, activation='relu'))
model.add(tf.keras.layers.Dense(15, activation='relu'))
model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
model.compile(optimizer='adam',loss='binary_crossentropy', metrics=['accuracy'])

history=model.fit(X_train, Y_train, epochs=100, batch_size=10,validation_data=(X_test,Y_test))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Потери на обучающей выборке')
plt.plot(history.history['val_loss'], label='Потери на тестовой выборке')
plt.title('Потери')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Точность на обучающей выборке')
plt.plot(history.history['val_accuracy'], label='Точность на тестовой выборке')
plt.title('Точность')
plt.legend()

plt.show()
