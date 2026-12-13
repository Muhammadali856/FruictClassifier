# Import TensorFlow and the necessary Keras modules for training MobileNetV2
# In this file I will train my own AI model using the MobileNetV2 architecture and a dataset of fruit images. 
# The trained model will be saved for later use in the FruitRecognition.

# Hiding TensorFlow logs to avoid cluttering the output with unnecessary information
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

# Load images from the dataset folder, resize them to 224x224, and split into 80% training and 20% validation

train_data, val_data = keras.utils.image_dataset_from_directory(
    "/home/ali_2007/dataset",
    image_size=(224, 224),
    batch_size=32,
    validation_split=0.2,
    subset="both",
    seed=42
)

# Now I need to download the pretrained MobileNetV2 model without its 1000 classes

base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Freeze the base model to prevent its weights from being updated during training

# Creating a classification model using MobileNetV2 with 3 output classes

inputs = keras.Input(shape=(224, 224, 3))

x = layers.Rescaling(1./127.5, offset=-1)(inputs)  # Rescale pixel values to [-1, 1]

x = base_model(x, training=False)  # Pass the inputs through the base model
x = layers.GlobalAveragePooling2D()(x)  # Global average pooling to reduce the spatial dimensions

outputs = layers.Dense(len(train_data.class_names), activation="softmax")(x)  # Final dense layer with softmax activation for 3 classes

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[early_stopping]
)

model.save("fruit_classifier_model_1.keras")  # Save the trained model for later use