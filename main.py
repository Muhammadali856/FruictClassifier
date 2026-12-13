# Hiding TensorFlow logs to avoid cluttering the output with unnecessary information
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from io import BytesIO
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import numpy as np
from PIL import Image, ImageOps
import requests
import tensorflow as tf


# --------------------------------------------------
# Load trained FruitRecognition model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fruit_classifier_model_1.keras"

model = tf.keras.models.load_model(MODEL_PATH)




CLASS_NAMES = ["Apple", "Avocado","Banana", "Cherry", "Cucumber", "Dates", "Grape", "Kiwi", "Orange", "Strawberry"]


# --------------------------------------------------
# Image classification
# --------------------------------------------------

def classify_pil_image(pil_image: Image.Image):
    """Classify an image using our trained fruit model."""

    # Convert image to RGB
    rgb_image = pil_image.convert("RGB")

    # Resize image to MobileNetV2 input size
    resized = ImageOps.fit(
        rgb_image,
        (224, 224),
        method=Image.Resampling.BILINEAR
    )

    # Convert image to NumPy array
    image_array = np.array(resized, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Our trained model already includes normalization
    # Do not apply MobileNetV2 preprocess_input again

    # Make prediction
    predictions = model.predict(image_array, verbose=0)[0]

    # Sort predictions by confidence
    sorted_indices = np.argsort(predictions)[::-1]

    results = []

    for index in sorted_indices:
        fruit_name = CLASS_NAMES[index]
        confidence = float(predictions[index])

        results.append((fruit_name, confidence))

    return rgb_image, results


# --------------------------------------------------
# Graphical user interface
# --------------------------------------------------

class FruitClassifierApp:

    def __init__(self, root: tk.Tk):

        self.root = root

        self.root.title("FruitRecognition AI")

        self.root.geometry("800x650")

        self.root.minsize(600, 500)

        # ------------------------------------------
        # Controls
        # ------------------------------------------

        controls_frame = tk.Frame(
            root,
            padx=10,
            pady=10
        )

        controls_frame.pack(fill=tk.X)

        # Load local image button
        btn_file = tk.Button(
            controls_frame,
            text="Load Image",
            command=self.load_from_file,
            padx=10,
            pady=4
        )

        btn_file.pack(side=tk.LEFT)

        # URL input
        tk.Label(
            controls_frame,
            text="Image URL:"
        ).pack(side=tk.LEFT, padx=(10, 0))

        self.url_entry = tk.Entry(
            controls_frame,
            width=35
        )

        self.url_entry.pack(
            side=tk.LEFT,
            padx=6,
            fill=tk.X,
            expand=True
        )

        self.url_entry.bind(
            "<Return>",
            lambda event: self.load_from_url()
        )

        # Load URL button
        btn_url = tk.Button(
            controls_frame,
            text="Load URL",
            command=self.load_from_url,
            padx=10,
            pady=4
        )

        btn_url.pack(side=tk.LEFT)

        # Exit button
        btn_exit = tk.Button(
            controls_frame,
            text="Exit",
            command=self.close_app,
            padx=10,
            pady=4
        )

        btn_exit.pack(side=tk.LEFT, padx=(6, 0))

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_app
        )

        # ------------------------------------------
        # Prediction result
        # ------------------------------------------

        self.result_var = tk.StringVar(
            value="Select an image or enter a URL to classify a fruit."
        )

        result_label = tk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 12, "bold"),
            wraplength=750,
            justify=tk.CENTER,
            pady=10
        )

        result_label.pack(fill=tk.X)

        # ------------------------------------------
        # Image display
        # ------------------------------------------

        self.fig, self.ax = plt.subplots(
            figsize=(6, 4.2)
        )

        self.ax.axis("off")

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=root
        )

        self.canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True,
            padx=10,
            pady=(0, 10)
        )

    # ----------------------------------------------
    # Load image from computer
    # ----------------------------------------------

    def load_from_file(self):

        file_path = filedialog.askopenfilename(
            title="Select a Fruit Image",
            filetypes=[
                (
                    "Image Files",
                    "*.png *.jpg *.jpeg *.webp *.bmp"
                )
            ]
        )

        if not file_path:
            return

        try:
            with Image.open(file_path) as img:
                self.display_prediction(img.copy())

        except Exception as e:
            messagebox.showerror(
                "Error Opening Image",
                f"Could not open file:\n{e}"
            )

    # ----------------------------------------------
    # Load image from URL
    # ----------------------------------------------

    def load_from_url(self):

        url = self.url_entry.get().strip().strip('"').strip("'")

        if not url:
            messagebox.showwarning(
                "Missing URL",
                "Please enter an image URL first."
            )
            return

        try:
            response = requests.get(
                url,
                timeout=15
            )

            response.raise_for_status()

            with Image.open(BytesIO(response.content)) as img:
                self.display_prediction(img.copy())

        except Exception as e:
            messagebox.showerror(
                "Error Downloading Image",
                f"Could not load URL:\n{e}"
            )

    # ----------------------------------------------
    # Display prediction
    # ----------------------------------------------

    def display_prediction(self, raw_image: Image.Image):

        self.result_var.set(
            "Scanning image, please wait..."
        )

        self.root.update_idletasks()

        try:
            display_img, results = classify_pil_image(
                raw_image
            )

            # Highest-confidence prediction
            top_name, top_score = results[0]

            # Print all predictions in terminal
            print("\nFruit predictions:")

            for i, (name, score) in enumerate(
                results,
                start=1
            ):
                print(
                    f"{i}. {name}: {score:.2%}"
                )


            self.result_var.set(
                f"I am {top_score * 100:.2f}% sure that this is a {top_name}."
            )

            # Display image
            self.ax.clear()

            self.ax.imshow(display_img)

            self.ax.set_title(
                f"{top_name} - {top_score:.2%} confidence"
            )

            self.ax.axis("off")

            self.fig.tight_layout()

            self.canvas.draw()

        except Exception as e:
            self.result_var.set(
                "Could not classify the image."
            )

            messagebox.showerror(
                "Classification Error",
                str(e)
            )

    # ----------------------------------------------
    # Close application
    # ----------------------------------------------

    def close_app(self):

        plt.close(self.fig)

        self.root.quit()

        self.root.destroy()


# --------------------------------------------------
# Start application
# --------------------------------------------------

if __name__ == "__main__":

    root = tk.Tk()

    app = FruitClassifierApp(root)

    root.mainloop()