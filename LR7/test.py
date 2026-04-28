import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import numpy as np

# Твои проверенные параметры
top_words = 20000
max_review_length = 500

(X_train, Y_train), (X_test, Y_test) = keras.datasets.imdb.load_data(num_words=top_words)
X_train = keras.preprocessing.sequence.pad_sequences(X_train, maxlen=max_review_length)
X_test = keras.preprocessing.sequence.pad_sequences(X_test, maxlen=max_review_length)

# Функция, которая создает ТВОЮ модель
def build_your_model():
    model = keras.models.Sequential([
        keras.layers.Input(shape=(max_review_length,)),
        keras.layers.Embedding(top_words, 32),
        keras.layers.LSTM(100),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# --- АНСАМБЛЬ ТРЁХ ТВОИХ МОДЕЛЕЙ ---
models = []
num_ensembles = 3

for i in range(num_ensembles):
    print(f"\nОбучаю копию №{i+1}...")
    m = build_your_model()
    
    # Хитрость: обучаем каждую на чуть разных данных (случайный шаффл)
    indices = np.random.permutation(len(X_train))
    m.fit(X_train[indices], Y_train[indices], epochs=3, batch_size=512, verbose=1)
    models.append(m)

# --- ГУМАННОЕ ОБЪЕДИНЕНИЕ (Soft Voting) ---
print("\nСобираем голоса...")
preds = [m.predict(X_test, batch_size=512) for m in models]
# Просто усредняем вероятности
final_pred = np.mean(preds, axis=0)

# Считаем точность
final_acc = np.mean((final_pred > 0.5).astype("int") == Y_test.reshape(-1,1))
print(f"\nТвоя одиночная модель давала (примерно): ~90%")
print(f"Твой ансамбль из 3-х копий выдал: {final_acc*100:.2f}%")