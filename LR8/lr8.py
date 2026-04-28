import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import matplotlib.pyplot as plt 
import sys

def textToPatterns(raw_text,seq_length,chars):
    char_to_int = dict((c, i) for i, c in enumerate(chars))
    n_chars = len(raw_text)
    dataX = []
    dataY = []
    for i in range(0, n_chars - seq_length, 1):
            seq_in = raw_text[i:i + seq_length]
            seq_out = raw_text[i + seq_length]
            dataX.append([char_to_int[char] for char in seq_in])
            dataY.append(char_to_int[seq_out])
    return dataX,dataY

def compileModel(inp_shape,out_shape,weights_filename=None):
    model = keras.models.Sequential()
    model.add(keras.layers.Input(inp_shape))
    model.add(keras.layers.LSTM(256))
    model.add(keras.layers.Dropout(0.2))
    model.add(keras.layers.Dense(out_shape, activation='softmax'))
    if weights_filename:
        model.load_weights(weights_filename)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

class TextGeneratorCallback(keras.callbacks.Callback):
    def __init__(self, X, chars, gen_len):
        super().__init__()
        self.dataX = X
        self.chars = chars
        self.gen_len = gen_len
    def on_epoch_end(self, epoch, logs=None):
        if(epoch % 5==0):
            pattern = self.dataX[np.random.randint(0, len(self.dataX) - 1)]
            genetateText(self.model, pattern, self.gen_len, self.chars)

def fitModel(model,X,Y,chars,dataX):
    filepath="weights-improvement-{epoch:02d}-{loss:.4f}.keras"
    checkpoint = keras.callbacks.ModelCheckpoint(filepath, monitor='loss', verbose=1, save_best_only=True, mode='min')
    text_gen_callback = TextGeneratorCallback(dataX, chars, 1000)   
    tensorboard_callback = keras.callbacks.TensorBoard(log_dir="logs", update_freq='epoch')
    callbacks_list = [checkpoint, tensorboard_callback]
    return model.fit(X, Y, epochs=40, batch_size=1024, callbacks=callbacks_list)

def genetateText(model,pattern,gen_len,chars):
    int_to_char = dict((i, c) for i, c in enumerate(chars))
    print("Seed:","\"", ''.join([int_to_char[value] for value in pattern]), "\"")
    for i in range(gen_len):
            X = np.reshape(pattern, (1, len(pattern), 1))/float(len(chars))
            prediction = model.predict(X, verbose=0)
            index = np.argmax(prediction)
            result = int_to_char[index]
            sys.stdout.write(result)
            pattern.append(index)
            pattern = pattern[1:len(pattern)]
    print("\nDone.")

def plotHist(history):
    plt.plot(history.history['loss'])
    plt.title('Потери')
    plt.legend()
    plt.show()


filename = "wonderland.txt"
seq_length = 100
raw_text = open(filename).read().lower()

chars = sorted(list(set(raw_text)))
dataX,dataY=textToPatterns(raw_text,seq_length,chars)

print("Total Characters: ", len(raw_text))
print("Total Vocab: ", len(chars))
print("Total Patterns: ", len(dataX))
print(dataX[0],dataY[0])
X = np.reshape(dataX, (len(dataX), seq_length, 1))/ float(len(chars))
Y = keras.utils.to_categorical(dataY)

choise=int(input("\n1. Fit model\n2. Generate text\n"))
if choise==1:
    model=compileModel(inp_shape=(X.shape[1], X.shape[2]),out_shape=Y.shape[1])
    history=fitModel(model,X,Y,chars,dataX)
    plotHist(history)
elif choise==2:
    weights_filename=input("Weights filename: ")
    model=compileModel(inp_shape=(X.shape[1], X.shape[2]),out_shape=Y.shape[1],weights_filename=weights_filename)
    pattern = dataX[np.random.randint(0, len(dataX)-1)]
    genetateText(model,pattern,1000,chars)

