import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


stock = "AAPL"        

data = yf.download(stock,
                   start="2015-01-01",
                   end="2024-12-31")

print(data.head())

close_data = data[['Close']]

scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(close_data)

training_size = int(len(scaled_data)*0.8)

train_data = scaled_data[:training_size]
test_data = scaled_data[training_size:]

time_step = 60

def create_dataset(dataset, time_step):

    X = []
    Y = []

    for i in range(len(dataset)-time_step-1):

        X.append(dataset[i:(i+time_step),0])

        Y.append(dataset[i+time_step,0])

    return np.array(X), np.array(Y)

X_train, y_train = create_dataset(train_data,time_step)
X_test, y_test = create_dataset(test_data,time_step)

X_train = X_train.reshape(X_train.shape[0],
                          X_train.shape[1],
                          1)

X_test = X_test.reshape(X_test.shape[0],
                        X_test.shape[1],
                        1)

print(X_train.shape)
print(X_test.shape)

model = Sequential()

model.add(LSTM(64,
               return_sequences=True,
               input_shape=(time_step,1)))

model.add(Dropout(0.2))

model.add(LSTM(64,
               return_sequences=False))

model.add(Dropout(0.2))

model.add(Dense(25))

model.add(Dense(1))

model.compile(optimizer='adam',
              loss='mean_squared_error')

model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test,y_test),
    epochs=20,
    batch_size=32,
    verbose=1
)

train_predict = model.predict(X_train)

test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)

test_predict = scaler.inverse_transform(test_predict)

y_train_original = scaler.inverse_transform(
    y_train.reshape(-1,1)
)

y_test_original = scaler.inverse_transform(
    y_test.reshape(-1,1)
)

rmse = np.sqrt(mean_squared_error(
    y_test_original,
    test_predict
))

mae = mean_absolute_error(
    y_test_original,
    test_predict
)

print("\nRMSE:",rmse)
print("MAE :",mae)

plt.figure(figsize=(10,5))

plt.plot(history.history['loss'],
         label='Training Loss')

plt.plot(history.history['val_loss'],
         label='Validation Loss')

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.show()

plt.figure(figsize=(14,6))

plt.plot(y_test_original,
         label='Actual Price')

plt.plot(test_predict,
         label='Predicted Price')

plt.title(stock+" Stock Price Prediction")

plt.xlabel("Time")

plt.ylabel("Price")

plt.legend()

plt.show()



last60 = scaled_data[-60:]

X_future = np.array(last60)

X_future = X_future.reshape(1,60,1)

future_price = model.predict(X_future)

future_price = scaler.inverse_transform(future_price)

print("\nNext Day Predicted Price:")

print(future_price)

model.save("lstm_stock_model.keras")

print("\nModel Saved Successfully!")
