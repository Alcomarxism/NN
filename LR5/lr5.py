import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import matplotlib.pyplot as plt 

batch_size = 256 
num_epochs = 20
kernel_size = 3
pool_size = 2 
conv_depth_1 = 32 
conv_depth_2 = 64 
drop_prob_1 = 0.25
drop_prob_2 = 0.5 
hidden_size = 512 

(X_train, Y_train), (X_test, Y_test) = keras.datasets.cifar10.load_data()
num_train, height, width,depth = X_train.shape
num_classes = np.unique(Y_train).shape[0] 

max=np.max(X_train)
X_train = X_train.astype('float32') / max
X_test = X_test.astype('float32') / max
Y_train = keras.utils.to_categorical(Y_train, num_classes)
Y_test = keras.utils.to_categorical(Y_test, num_classes)

inp = keras.layers.Input(shape=(height, width, depth)) 
conv_1 = keras.layers.Convolution2D(conv_depth_1, (kernel_size, kernel_size), padding='same', activation='relu')(inp)
conv_2 = keras.layers.Convolution2D(conv_depth_1, (kernel_size, kernel_size), padding='same', activation='relu')(conv_1)
pool_1 = keras.layers.MaxPooling2D(pool_size=(pool_size, pool_size))(conv_2)
drop_1 = keras.layers.Dropout(drop_prob_1)(pool_1)
conv_3 = keras.layers.Convolution2D(conv_depth_2, (kernel_size, kernel_size), padding='same', activation='relu')(drop_1)
conv_4 = keras.layers.Convolution2D(conv_depth_2, (kernel_size, kernel_size), padding='same', activation='relu')(conv_3)
pool_2 = keras.layers.MaxPooling2D(pool_size=(pool_size, pool_size))(conv_4)
drop_2 = keras.layers.Dropout(drop_prob_1)(pool_2)
flat = keras.layers.Flatten()(drop_2)
hidden = keras.layers.Dense(hidden_size, activation='relu')(flat)
drop_3 = keras.layers.Dropout(drop_prob_2)(hidden)
out = keras.layers.Dense(num_classes, activation='softmax')(drop_3)
model = keras.models.Model(inputs=inp, outputs=out) 
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']) 

history=model.fit(X_train,Y_train,batch_size=batch_size,epochs=num_epochs,validation_data=(X_test,Y_test))
test_loss, test_acc =model.evaluate(X_test, Y_test, verbose=1) 
print('test_acc:', test_acc)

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