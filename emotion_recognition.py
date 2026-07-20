import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical

# -------------------------------
# Feature Extraction (MFCC)
# -------------------------------
def extract_features(file_path, max_pad_len=174):
    try:
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        
        # Padding
        pad_width = max_pad_len - mfcc.shape[1]
        if pad_width > 0:
            mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_pad_len]
        
        return mfcc
    except Exception as e:
        print("Error:", e)
        return None

# -------------------------------
# Load Dataset
# -------------------------------
data = []
labels = []

dataset_path = "dataset"

for emotion in os.listdir(dataset_path):
    emotion_path = os.path.join(dataset_path, emotion)
    
    for file in os.listdir(emotion_path):
        file_path = os.path.join(emotion_path, file)
        
        features = extract_features(file_path)
        if features is not None:
            data.append(features)
            labels.append(emotion)

# Convert to numpy arrays
X = np.array(data)
y = np.array(labels)

# Reshape for CNN
X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)

# Encode labels
le = LabelEncoder()
y_encoded = to_categorical(le.fit_transform(y))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# -------------------------------
# Build CNN Model
# -------------------------------
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(40,174,1)))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(y_encoded.shape[1], activation='softmax'))

# Compile model
model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# -------------------------------
# Evaluate Model
# -------------------------------
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# -------------------------------
# Predict New Audio
# -------------------------------
def predict_emotion(file_path):
    features = extract_features(file_path)
    features = features.reshape(1, 40, 174, 1)
    
    prediction = model.predict(features)
    emotion = le.inverse_transform([np.argmax(prediction)])
    
    return emotion[0]

# Example prediction
print("Prediction:", predict_emotion("test.wav"))