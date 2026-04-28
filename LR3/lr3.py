import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
seed=1917

(train_data, train_targets), (test_data, test_targets) = tf.keras.datasets.boston_housing.load_data()

data = np.concatenate((train_data, test_data), axis=0)
targets = np.concatenate((train_targets, test_targets), axis=0)
data = StandardScaler().fit_transform(data)

def build_model(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.Input(shape=(train_data.shape[1],)))
    model.add(tf.keras.layers.Dense(64, activation='relu'))
    model.add(tf.keras.layers.Dense(64, activation='relu'))
    model.add(tf.keras.layers.Dense(1))
    model.compile(optimizer='rmsprop', loss='mse', metrics=['mae'])
    return model

k = 4
num_val_samples = len(data) // k
num_epochs =15
history=[]
all_scores = []
for i in range(k):
    print('processing fold #', i)
    val_data = data[i * num_val_samples: (i + 1) * num_val_samples]
    val_targets = targets[i * num_val_samples: (i + 1) * num_val_samples]
    partial_train_data = np.concatenate([data[:i * num_val_samples], data[(i + 1) * num_val_samples:]], axis=0)
    partial_train_targets = np.concatenate([targets[:i * num_val_samples], targets[(i + 1) * num_val_samples:]], axis=0)
    model = build_model(seed)
    history.append(model.fit(partial_train_data, partial_train_targets, epochs=num_epochs, batch_size=1,validation_data=(val_data,val_targets), verbose=0))
    val_mse, val_mae = model.evaluate(val_data, val_targets, verbose=0)
    all_scores.append(val_mae)
print(np.mean(all_scores))

plt.figure(figsize=(12, 4))
for i in range(k):
    plt.subplot(1, 2, 1)
    plt.plot(history[i].history['loss'], label='Обучающая выборка ('+str(i)+' проверка)',linestyle=':')
    plt.plot(history[i].history['val_loss'], label='Тестовая выборка ('+str(i)+' проверка)',linestyle=':')
    plt.title('Потери')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history[i].history['mae'], label='Обучающая выборка ('+str(i)+' проверка)',linestyle=':')
    plt.plot(history[i].history['val_mae'], label='Тестовая выборка ('+str(i)+' проверка)',linestyle=':')
    plt.title('Средняя абсолютная ошибка')
    plt.legend()
    sumloss=history[i].history['loss'] if i==0 else np.add(history[i].history['loss'],sumloss)
    summae=history[i].history['mae'] if i==0 else np.add(history[i].history['mae'],summae)
    sumvalloss=history[i].history['val_loss'] if i==0 else np.add(history[i].history['val_loss'],sumvalloss)
    sumvalmae=history[i].history['val_mae'] if i==0 else np.add(history[i].history['val_mae'],sumvalmae)

plt.subplot(1, 2, 1)
plt.plot(sumloss/k, label='Обучающая выборка (в среднем)',linewidth=3)
plt.plot(sumvalloss/k, label='Тестовая выборка (в среднем)',linewidth=3)
plt.title('Потери')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(summae/k, label='Обучающая выборка (в среднем)',linewidth=3)
plt.plot(sumvalmae/k, label='Тестовая выборка (в среднем)',linewidth=3)
plt.title('Средняя абсолютная ошибка')
plt.legend()

plt.show()

