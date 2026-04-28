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

def buildModel1(top_words,max_review_length):
    model = keras.models.Sequential()
    model.add(keras.layers.Input(shape=(max_review_length,)))
    model.add(keras.layers.Embedding(top_words, 32))
    model.add(keras.layers.LSTM(100,dropout=0.3))
    model.add(keras.layers.Dropout(0.5))
    model.add(keras.layers.Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def buildModel2(top_words,max_review_length):
    model = keras.models.Sequential()
    model.add(keras.layers.Input(shape=(max_review_length,)))
    model.add(keras.layers.Embedding(top_words, 32))
    model.add(keras.layers.Conv1D(filters=32, kernel_size=3, padding='same', activation='relu'))
    model.add(keras.layers.MaxPooling1D(pool_size=2))
    model.add(keras.layers.LSTM(100,dropout=0.3))
    model.add(keras.layers.Dropout(0.5))
    model.add(keras.layers.Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def buildModel3(top_words):
    model = keras.models.Sequential()
    model.add(keras.layers.Input(shape=(top_words,)))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dropout(0.3))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dropout(0.2))
    model.add(keras.layers.Dense(50, activation = "relu"))
    model.add(keras.layers.Dense(1, activation = "sigmoid"))
    model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])
    return model

def buildEnsambeModel(top_words,max_review_length,modelslstm,modelsdense):
    inputlstm = keras.layers.Input(shape=(max_review_length,))
    inputdense = keras.layers.Input(shape=(top_words,))
    models_out=[]
    for model in modelslstm:
        model.trainable = False
        models_out.append(model(inputlstm))
    for model in modelsdense:
        model.trainable = False
        models_out.append(model(inputdense))
    output = keras.layers.Average()(models_out)
    ensemble_model = keras.models.Model(inputs=[inputlstm,inputdense], outputs=output)
    ensemble_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return ensemble_model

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

top_words=10000
max_review_length = 500

(X_train, Y_train), (X_test, Y_test) = keras.datasets.imdb.load_data(num_words=top_words)
data = np.concatenate((X_train, X_test), axis=0)
targets = np.concatenate((Y_train, Y_test), axis=0)

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(data, targets, test_size=0.2,random_state=1917,stratify=targets)

X_train_lstm = keras.preprocessing.sequence.pad_sequences(X_train, maxlen=max_review_length)
X_test_lstm = keras.preprocessing.sequence.pad_sequences(X_test, maxlen=max_review_length)
X_train_dense = vectorize(X_train,top_words)
X_test_dense = vectorize(X_test,top_words)
Y_train = np.array(Y_train).astype("float32")
Y_test = np.array(Y_test).astype("float32")

model_3=buildModel3(top_words)
history=model_3.fit(X_train_dense, Y_train, validation_data=(X_test_dense, Y_test), epochs=2, batch_size=1024)
plotHist(history)

model_1=buildModel1(top_words,max_review_length)
history=model_1.fit(X_train_lstm, Y_train, validation_data=(X_test_lstm, Y_test), epochs=5, batch_size=1024)
plotHist(history)

model_2=buildModel2(top_words,max_review_length)
history=model_2.fit(X_train_lstm, Y_train, validation_data=(X_test_lstm, Y_test), epochs=5, batch_size=1024)
plotHist(history)

ensemble_model=buildEnsambeModel(top_words,max_review_length,[model_1,model_2],[model_3])
test_loss, test_acc =ensemble_model.evaluate([X_test_lstm,X_test_dense], Y_test,batch_size=1024) 
print('ensamble_acc:', test_acc)

review=input("Review: ")
while review:
    review=code(review,top_words)
    inp_lstm = keras.preprocessing.sequence.pad_sequences(review, maxlen=max_review_length)
    inp_dense=vectorize(review,top_words)
    res=ensemble_model.predict([inp_lstm,inp_dense])
    if res>=0.5:
        print("Positive review")
    else:
        print("Negative review")
    review=input("Review: ")