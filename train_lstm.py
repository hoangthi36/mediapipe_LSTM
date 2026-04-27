import numpy as np
import pandas as pd

from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout

from sklearn.model_selection import train_test_split

#doc du lieu
bodyswing_df = pd.read_csv("lac nguoi.txt")
handswing_df = pd.read_csv("lac tay.txt")

X = []
y = []
no_of_timesteps = 10

dataset = bodyswing_df.iloc[:,1:].values
n_samples = len(dataset)
for i in range(no_of_timesteps ,n_samples):
    X.append(dataset[i-no_of_timesteps:i,:])
    y.append(1)

dataset = handswing_df.iloc[:,1:].values
n_samples = len(dataset)
for i in range(no_of_timesteps ,n_samples):
    X.append(dataset[i-no_of_timesteps:i,:])
    y.append(0)

X, y = np.array(X), np.array(y)
print(X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)
model = Sequential()
#xay mang , tu do design
model.add(LSTM(50, return_sequences= True, input_shape=( X_train.shape[1],X_train.shape[2])))
model.add(Dropout(0.2)) # cho vao de tranh overfiting
model.add(LSTM(50, return_sequences = True))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences= True))
model.add(Dropout(0.2))
model.add(LSTM(units = 50))
model.add(Dropout(0.2))

model.add(Dense(units=1, activation="sigmoid"))# neu la 0 thi la handswing<0,5 , 1 la bodyswing>0,5 vi o day cho co 2 class
#neu co nhieu hon 3 class thu dung
#model.add(Dense(units =3 , activation="softmax")

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

model.save("model.h5")

