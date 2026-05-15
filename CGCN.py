
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_HEIGHT = 256
IMG_WIDTH = 256


def dice_loss(pred, target, smooth=1.):
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth)/(pred.sum() + target.sum() + smooth)
    return 1. - dice

def iou_score(pred, target, smooth=1.):
    intersection = (pred & target).sum().float()
    union = (pred | target).sum().float()
    iou = (intersection + smooth) / (union + smooth)
    return iou

def dice_coef(pred, target, smooth=1.):
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth)/(pred.sum() + target.sum() + smooth)
    return dice

def GCN(input_size=(IMG_HEIGHT, IMG_WIDTH, 3)):
    inputs = keras.Input(input_size)
   
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool1)
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool2)
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
    
    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool3)
    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv4)
    drop4 = layers.Dropout(0.5)(conv4)
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(drop4)

    up5 = layers.Conv2D(512, 2, activation='relu', padding='same', kernel_initializer='he_normal')(layers.UpSampling2D(size=(2, 2))(pool4))
    merge5 = layers.concatenate([drop4, up5], axis=3)
    conv5 = layers.Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(merge5)
    conv5 = layers.Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv5)

    up6 = layers.Conv2D(256, 2, activation='relu', padding='same', kernel_initializer='he_normal')(layers.UpSampling2D(size=(2, 2))(conv5))
    merge6 = layers.concatenate([conv3, up6], axis=3)
    conv6 = layers.Conv2D(256,3, activation='relu', padding='same', kernel_initializer='he_normal')(merge6)
    conv6 = layers.Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv6)

    return keras.Model(inputs=inputs, outputs=conv6)

model = GCN()
num_layers = len(model.layers)
print("Number of layers:", num_layers)
for layer in model.layers:
    print(layer.name)
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import normalize, to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense 
image_directory='dataset/'
no_tumor_images=os.listdir(image_directory+ 'NonDemented/')
yes_tumor_images=os.listdir(image_directory+ 'MildDemented/')
print('NonDemented: ', len(no_tumor_images))
print('MildDemented: ',len(yes_tumor_images))
dataset=[]
label=[]
INPUT_SIZE=64
for i , image_name in enumerate(no_tumor_images):
    if(image_name.split('.')[1]=='jpg'):
        image=cv2.imread(image_directory+'NonDemented/'+image_name)
        image=Image.fromarray(image,'RGB')
        image=image.resize((INPUT_SIZE,INPUT_SIZE))
        dataset.append(np.array(image))
        label.append(0)

for i , image_name in enumerate(yes_tumor_images):
    if(image_name.split('.')[1]=='jpg'):
        image=cv2.imread(image_directory+'MildDemented/'+image_name)
        image=Image.fromarray(image, 'RGB')
        image=image.resize((INPUT_SIZE,INPUT_SIZE))
        dataset.append(np.array(image))
        label.append(1)
dataset=np.array(dataset)
label=np.array(label)
print('Dataset: ',len(dataset))
print('Label: ',len(label))
# ## Train-Test Split


X_train, X_test, y_train, y_test = train_test_split(dataset, label, test_size=0.21, random_state=2523)

# ## Normalize the Data
X_train = normalize(X_train, axis=1)
X_test = normalize(X_test, axis=1)

model=GCN()
model=Sequential()
model.add(Conv2D(32, (3,3),activation='relu', input_shape=(INPUT_SIZE, INPUT_SIZE, 3)))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(32, (3,3),activation='relu', kernel_initializer='he_uniform'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(64, (3,3),activation='relu', kernel_initializer='he_uniform'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
model.add(Dense(64,activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(1,activation='sigmoid'))
model.compile(optimizer=tf.keras.optimizers.Adam(lr=1e-4), loss=dice_loss, metrics=[dice_coef])

model.summary()

# compile the model
model.compile(loss='binary_crossentropy',optimizer='adam', metrics=['accuracy'])
from tensorflow.keras.utils import plot_model
plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)

# ## Model Fit

history=model.fit(X_train, y_train, 
batch_size=32, 
verbose=1, epochs=20, 
validation_data=(X_test, y_test),
shuffle=False)
plt.figure(0)
plt.plot(history.history['accuracy'], label='training accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.title('Accuracy')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend()
plt.show()
plt.figure(1)
plt.plot(history.history['loss'], label='training loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title('Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend()
plt.show()


# ## Save the Model

model.save('CGCN.h5')


# ## Save the Model

model.save('CGCN.h5')


# ## Load Model 

model = load_model('CGCN.h5')
model_json = model.to_json()
with open('model_architecture.json', 'w') as f:
    f.write(model_json)

# ## Make Prediction on New Data

model.load_weights('CGCN.h5')
y_pred = model.predict(X_test)
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
y_pred = model.predict(X_test)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

acc = accuracy_score(y_test, y_pred.round())
precision = precision_score(y_test, y_pred.round())
recall = recall_score(y_test, y_pred.round())
f1 = f1_score(y_test, y_pred.round())



# Predict the labels of the test set using the trained model
y_pred = model.predict(X_test)

# Convert predicted probabilities to binary predictions
y_pred_binary = (y_pred > 0.5).astype(int)


# Calculate TP, FP, FN, TN
TP = ((y_pred_binary == 1) & (y_test == 1)).sum()
FP = ((y_pred_binary == 1) & (y_test == 0)).sum()
FN = ((y_pred_binary == 0) & (y_test == 1)).sum()
TN = ((y_pred_binary == 0) & (y_test == 0)).sum()

from sklearn.metrics import confusion_matrix, classification_report, mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Calculate the confusion matrix
cm = confusion_matrix(y_test, y_pred_binary)

# Calculate the classification report
cr = classification_report(y_test, y_pred_binary, output_dict=True)

# Calculate sensitivity
sensitivity = TP / (TP + FN)

# Calculate positive detection probability
positive_detection_prob = TP / (TP + FP)

# Calculate negative detection probability
negative_detection_prob = TN / (TN + FN)

# Calculate false discovery rate
false_discovery_rate = FP / (TP + FP)

# Calculate mean squared error
mse = mean_squared_error(y_test, y_pred)

# Calculate peak signal-to-noise ratio
psnr = 20 * np.log10(np.max(y_test)) - 10 * np.log10(mse)

# Print the results
print("True Positives: ", TP)
print("False Positives: ", FP)
print("False Negatives: ", FN)
print("True Negatives: ", TN)
print("Sensitivity: ", sensitivity)
print("Positive Detection Probability: ", positive_detection_prob)
print("Negative Detection Probability: ", negative_detection_prob)
print("False Discovery Rate: ", false_discovery_rate)
print("Mean Squared Error: ", mse)
print("Peak Signal-to-Noise Ratio: ", psnr)
import math

# Calculate sensitivity, specificity
sensitivity = TP / (TP + FN)
specificity = TN / (TN + FP)

# Calculate gmean
gmean = math.sqrt(sensitivity * specificity)

# Print the result
print("G-Mean: ", gmean)
from sklearn.metrics import roc_curve


# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Plot ROC curve
plt.plot(fpr, tpr, label='ROC curve')
plt.plot([0, 1], [0, 1], 'k--', label='Random guess')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('ROC curve')
plt.legend()
plt.show()

import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

# Get predictions
y_pred = model.predict(X_test)
y_pred_binary = (y_pred > 0.5).astype(int)

# Get confusion matrix
cm = confusion_matrix(y_test, y_pred_binary)

# Print confusion matrix
print("Confusion matrix:")
print(cm)
#Confusion matrix:
#[[TN  FP]
# [FN  TP]]
print('Accuracy:', acc)
print('Precision:', precision)
print('Recall:', recall)
print('F1 score:', f1)
scores = model.evaluate(X_test, y_test, verbose=0)
print('Test loss:', scores[0])
print('Test accuracy:', scores[1])









