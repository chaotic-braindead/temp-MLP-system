import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model


MODEL_PATH = "Models/liver_mlp_model.keras"
model = load_model(MODEL_PATH)


class_names = ["Benign", "Malignant", "Normal"]


# Image preprocessing for prediction
def preprocess_image(image_path):
    img = Image.open(image_path)

    # Determine expected input shape
    inp_shape = model.input_shape  # e.g. (None, H, W, C)

    if len(inp_shape) == 4:
        # CNN: (batch, height, width, channels)
        _, H, W, C = inp_shape
        # Ensure correct color mode
        if C == 1:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        img = img.resize((W, H))
        arr = np.array(img, dtype=np.float32) / 255.0
        # For single-channel, add channel axis
        if C == 1:
            arr = arr[..., np.newaxis]
        # Add batch dimension
        return np.expand_dims(arr, axis=0)

    elif len(inp_shape) == 2:
        # MLP on flattened inputs: (batch, features)
        _, features = inp_shape
        side = (
            int(np.sqrt(features / 3)) if features % 3 == 0 else int(np.sqrt(features))
        )
        # Choose RGB if divisible by 3, else grayscale
        if features % 3 == 0:
            img = img.convert("RGB")
        else:
            img = img.convert("L")
        img = img.resize((side, side))
        arr = np.array(img, dtype=np.float32) / 255.0
        flat = arr.flatten()
        return flat.reshape(1, -1)

    else:
        raise ValueError(f"Unsupported model input shape: {inp_shape}")


# GUI callback
def select_and_predict():
    path = filedialog.askopenfilename(
        title="Select Liver Ultrasound Image",
        filetypes=[("Image", "*.png *.jpg *.jpeg *.bmp")],
    )
    if not path:
        return

    try:
        # Preprocess and predict
        input_data = preprocess_image(path)
        preds = model.predict(input_data)[0]  # shape: (num_classes,)

        # Sort classes by probability descending
        sorted_idx = np.argsort(preds)[::-1]

        # Build the display text
        top_idx = sorted_idx[0]
        top_conf = preds[top_idx]
        lines = [f"{class_names[i]}: {preds[i]:.2f}" for i in sorted_idx]

        text = (
            f"Top Prediction: {class_names[top_idx]} ({top_conf:.2f})\n\n"
            "All Probabilities:\n" + "\n".join(lines)
        )

        # Display image
        img = Image.open(path)
        img.thumbnail((250, 250))
        photo = ImageTk.PhotoImage(img)
        image_label.config(image=photo)
        image_label.image = photo

        result_label.config(text=text)

    except Exception as ex:
        messagebox.showerror("Error", f"Failed to process image:\n{ex}")


root = tk.Tk()
root.title("Liver Ultrasound Classifier")
root.geometry("400x600")

btn = tk.Button(root, text="Open Liver Ultrasound", command=select_and_predict)
btn.pack(pady=15)

image_label = tk.Label(root)
image_label.pack(pady=10)

result_label = tk.Label(
    root, text="Result will appear here.", font=("Courier", 10), justify="left"
)
result_label.pack(pady=10)

root.mainloop()
