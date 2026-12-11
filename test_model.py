import tensorflow as tf
import numpy as np

# Load our trained model
model = tf.keras.models.load_model("fruit_classifier_model_1.keras")

# Classes in alphabetical order
class_names = ["Apple", "Banana", "Orange"]

# Load an image
image = tf.keras.utils.load_img(
    "test.jpg",
    target_size=(224, 224)
)

# Convert image to numerical array
image_array = tf.keras.utils.img_to_array(image)

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Predict
predictions = model.predict(image_array, verbose=0)

# Get predicted class
predicted_index = np.argmax(predictions[0])

print(f"I am : {predictions[0][predicted_index] * 100:.2f}% confident that this is a {class_names[predicted_index]}.")