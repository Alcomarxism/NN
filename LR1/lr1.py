import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 

import keras
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn import model_selection
import matplotlib.pyplot as plt

seed=1917

df=pd.read_csv('iris.data',header=None)
ds=df.values

X=ds[:,0:4].astype(float)
Y=ds[:,4]

Y_e = LabelEncoder().fit_transform(Y)

X_train, X_test, Y_train_e, Y_test_e = model_selection.train_test_split(X, Y_e, test_size=0.1,random_state=seed,stratify=Y_e)
Y_train = keras.utils.to_categorical(Y_train_e)
Y_test = keras.utils.to_categorical(Y_test_e)

keras.utils.set_random_seed(seed)
model = keras.models.Sequential()
model.add(keras.layers.Input(shape=(4,)))
model.add(keras.layers.Dense(4, activation='relu'))
model.add(keras.layers.Dense(3, activation='softmax'))
model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

history=model.fit(X_train,Y_train,epochs=75,batch_size=1,validation_data=(X_test,Y_test))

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
