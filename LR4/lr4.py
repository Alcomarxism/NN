import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 

import tensorflow as tf
import matplotlib.pyplot as plt
import tkinter as tk
import numpy as np

mnist = tf.keras.datasets.mnist
(train_images, train_labels),(test_images, test_labels) = mnist.load_data()

print(len(train_images),len(test_images))
plt.imshow(train_images[0],cmap=plt.cm.binary)
plt.show()
print(train_labels[0])

train_images = train_images / 255.0
test_images = test_images / 255.0
train_labels = tf.keras.utils.to_categorical(train_labels)
test_labels = tf.keras.utils.to_categorical(test_labels)

model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(256, activation='relu'))
model.add(tf.keras.layers.Dense(10, activation='softmax'))
model.compile(optimizer='Adam',loss='categorical_crossentropy', metrics=['accuracy'])

history=model.fit(train_images, train_labels, epochs=5, batch_size=128,validation_data=(test_images,test_labels))
test_loss, test_acc = model.evaluate(test_images, test_labels)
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


class Recognizer:
    def __init__(self, root,model):
        self.model = model
        self.root = root
        self.cols, self.rows = 28, 28
        self.pixel_size = 20
        self.data = np.zeros((self.cols,self.rows))
        self.canvas = tk.Canvas(root, width=self.cols*self.pixel_size,height=self.rows*self.pixel_size, bg="white")
        self.canvas.pack(side="left")
        self.canvas.bind("<B1-Motion>", self.paint)
        self.sidebar = tk.Frame(root)
        self.sidebar.pack(side="right", fill="y")
        tk.Button(self.sidebar, text="Очистить", command=self.clear).pack(pady=20)
        tk.Button(self.sidebar, text="Распознать", command=self.recognize).pack(pady=20)
        self.res=tk.Text(self.sidebar, width=40, height=10)
        self.res.pack(pady=20)

    def paint(self, event):
        x = event.x // self.pixel_size
        y = event.y // self.pixel_size
        if 0 <= x < self.cols and 0 <= y < self.rows:
            self.data[y][x] = 1.0
            x1, y1 = x * self.pixel_size, y * self.pixel_size
            x2, y2 = x1 + self.pixel_size, y1 + self.pixel_size
            self.canvas.create_rectangle(x1, y1, x2, y2, fill='black', outline="gray90")          

    def clear(self):
        self.canvas.delete("all")
        self.data = np.zeros((self.cols,self.rows))
    def recognize(self):
        result=self.model.predict(np.expand_dims(self.data, axis=0))
        self.res.insert('1.0', 'Распознана цифра '+str(np.argmax(result[0]))+'\n')

root = tk.Tk()
app = Recognizer(root,model)
root.mainloop()