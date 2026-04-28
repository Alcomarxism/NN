import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import matplotlib.pyplot as plt 
from sklearn import model_selection


def decode(rewiewcoded):
    index = keras.datasets.imdb.get_word_index()
    reverse_index = dict([(value, key) for (key, value) in index.items()])
    decoded = " ".join( [reverse_index.get(i - 3, "#") for i in rewiewcoded] )
    return decoded

def code(review,top_worlds):
    index = keras.datasets.imdb.get_word_index()
    review=review.split(sep=' ')
    review=[index[w] for w in review if (w in index) and(index[w]<top_worlds)]
    review=np.expand_dims(review, axis=0)
    return review

def vectorize(sequences, dimension):
    results = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        results[i, sequence] = 1
    return results

def buildModel(top_words):
    model = keras.models.Sequential()
    model.add(keras.layers.Input(shape=(top_words,)))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dropout(0.3))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dropout(0.2))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dense(1, activation = "sigmoid"))
    model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])
    model.summary()
    return model

def plotHist(history):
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

top_words=20000

(X_train, Y_train), (X_test, Y_test) = keras.datasets.imdb.load_data(num_words=top_words)
data = np.concatenate((X_train, X_test), axis=0)
targets = np.concatenate((Y_train, Y_test), axis=0)

print("Categories:", np.unique(targets))
print("Number of unique words:", len(np.unique(np.hstack(data))))
length = [len(i) for i in data]
print("Average Review length:", np.mean(length))
print("Standard Deviation:", np.std(length))
print("Label:", targets[0])
print(data[0])
print(decode(data[0]))

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(data, targets, test_size=0.2,random_state=1917,stratify=targets)

X_train = vectorize(X_train,top_words)
X_test = vectorize(X_test,top_words)
Y_train = np.array(Y_train).astype("float32")
Y_test = np.array(Y_test).astype("float32")

model=buildModel(top_words)
history = model.fit(X_train,Y_train, epochs= 2, batch_size = 512, validation_data = (X_test, Y_test))
test_loss, test_acc =model.evaluate(X_test, Y_test) 
print('test_acc:', test_acc)

plotHist(history)

review=input("Review: ")
while review:
    review=code(review,top_words)
    inp=vectorize(review,top_words)
    res=model.predict(inp)
    if res>=0.5:
        print("Positive review")
    else:
        print("Negative review")
    review=input("Review: ")