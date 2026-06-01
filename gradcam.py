"""
gradcam.py
==========
Grad-CAM utility functions used by app.py.
Supports both the custom CNN and MobileNetV2 models.
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras


def get_last_conv_layer(model):
    """Auto-detect the last Conv2D layer name in a model."""
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in model.")


def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    """
    Generate a Grad-CAM heatmap for a given image and model.

    Parameters
    ----------
    model             : keras.Model
    img_array         : np.ndarray  shape (1, H, W, 3), pre-processed
    last_conv_layer_name : str
    pred_index        : int | None  — if None, uses argmax of prediction

    Returns
    -------
    heatmap : np.ndarray  shape (h, w)  values in [0, 1]
    """
    # Build a model that maps input → (last conv activations, final output)
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output,
        ],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    # Pool gradients over spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(original_img_rgb, heatmap, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Superimpose a Grad-CAM heatmap onto the original image.

    Parameters
    ----------
    original_img_rgb : np.ndarray  uint8, shape (H, W, 3)  RGB
    heatmap          : np.ndarray  float32, shape (h, w)  [0, 1]
    alpha            : float       blend weight for heatmap

    Returns
    -------
    overlaid : np.ndarray  uint8, shape (H, W, 3)  RGB
    """
    h, w = original_img_rgb.shape[:2]

    # Resize heatmap to match original image
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_color   = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb     = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlaid = cv2.addWeighted(original_img_rgb, 1 - alpha,
                               heatmap_rgb, alpha, 0)
    return overlaid


def run_gradcam_pipeline(model, img_array_preprocessed,
                         original_img_rgb, pred_index=None,
                         last_conv_layer_name=None):
    """
    Full Grad-CAM pipeline: heatmap generation + overlay.

    Parameters
    ----------
    model                   : keras.Model
    img_array_preprocessed  : np.ndarray  shape (1, H, W, 3)
    original_img_rgb        : np.ndarray  uint8 (H, W, 3)
    pred_index              : int | None
    last_conv_layer_name    : str | None  (auto-detected if None)

    Returns
    -------
    heatmap  : np.ndarray  [0, 1]
    overlaid : np.ndarray  uint8  RGB
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer(model)

    heatmap  = get_gradcam_heatmap(model, img_array_preprocessed,
                                   last_conv_layer_name, pred_index)
    overlaid = overlay_gradcam(original_img_rgb, heatmap)
    return heatmap, overlaid
