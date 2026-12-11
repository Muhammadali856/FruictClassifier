from io import BytesIO
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from PIL import Image, ImageOps
import requests
import tensorflow as tf

model = tf.keras.applications.MobileNetV2(weights="imagenet")


def classify_pil_image(pil_image: Image.Image):
    """Preprocess image, run MobileNetV2 prediction, and return top 3 results."""
    rgb_image = pil_image.convert("RGB")
    resized = ImageOps.fit(rgb_image, (224, 224), method=Image.Resampling.BILINEAR)

    image_array = np.array(resized, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)

    predictions = model.predict(image_array, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=3)[0]
    return rgb_image, decoded


class FruitClassifierApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MobileNetV2 Fruit & Image Classifier")
        self.root.geometry("760x620")

        controls_frame = tk.Frame(root, padx=10, pady=10)
        controls_frame.pack(fill=tk.X)


        btn_url = tk.Button(
            controls_frame,
            text="Load URL",
            command=self.load_from_url,
            padx=10,
            pady=4,
        )
        btn_url.pack(side=tk.LEFT)

        btn_exit = tk.Button(
            controls_frame,
            text="Exit",
            command=self.close_app,
            padx=10,
            pady=4,
        )
        btn_exit.pack(side=tk.LEFT, padx=(6, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.close_app)

        tk.Label(controls_frame, text="or Image URL:").pack(side=tk.LEFT)

        self.url_entry = tk.Entry(controls_frame, width=42)
        self.url_entry.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        self.url_entry.bind("<Return>", lambda _event: self.load_from_url())

        btn_url = tk.Button(
            controls_frame,
            text="Load URL",
            command=self.load_from_url,
            padx=10,
            pady=4,
        )
        btn_url.pack(side=tk.LEFT)

        self.result_var = tk.StringVar(
            value="Select a local file or enter a URL to classify an image."
        )
        result_label = tk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 11, "bold"),
            wraplength=730,
            justify=tk.CENTER,
            pady=6,
        )
        result_label.pack(fill=tk.X)

        self.fig, self.ax = plt.subplots(figsize=(6, 4.2))
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def load_from_file(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp")
            ],
        )
        if not file_path:
            return
        try:
            img = Image.open(file_path)
            self.display_prediction(img)
        except Exception as e:
            messagebox.showerror("Error Opening Image", f"Could not open file:\n{e}")

    def load_from_url(self):
        url = self.url_entry.get().strip().strip('"').strip("'")
        if not url:
            messagebox.showwarning("Missing URL", "Please enter an image URL first.")
            return
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content))
            self.display_prediction(img)
        except Exception as e:
            messagebox.showerror("Error Downloading Image", f"Could not load URL:\n{e}")

    def display_prediction(self, raw_image: Image.Image):
        self.result_var.set("Scanning the image, please wait...")
        self.root.update_idletasks()

        display_img, decoded = classify_pil_image(raw_image)
        top_id, top_name, top_score = decoded[0]

        print("Top 3 predicted categories:")
        for i, (_, name, score) in enumerate(decoded, start=1):
            print(f"{i}. {name}: {score:.2%}")

        top3_text = "  |  ".join(
            f"#{i} {name.replace('_', ' ')}: {score:.2%}"
            for i, (_, name, score) in enumerate(decoded, start=1)
        )
        self.result_var.set(
            f"Top Prediction: {top_name.replace('_', ' ')} ({top_score:.2%})\n{top3_text}"
        )

        self.ax.clear()
        self.ax.imshow(display_img)
        self.ax.set_title(f"{top_score:.2%} sure: {top_name.replace('_', ' ')}")
        self.ax.axis("off")
        self.fig.tight_layout()
        self.canvas.draw()

    

    def close_app(self):
        plt.close(self.fig)
        self.root.quit()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FruitClassifierApp(root)
    root.mainloop()