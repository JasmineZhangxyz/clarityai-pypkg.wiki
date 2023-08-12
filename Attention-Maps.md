# class AttentionMapGenerator:

Creates attention maps for layers of a CNN.

Attributes:
* model (tf.keras.Model): The loaded CNN model used for generating attention maps.

Methods:
* __init__(model_path): Initializes the AttentionMapGenerator with a pre-trained CNN model.

* generate_heatmaps(img, layer_indices): Generates attention heatmaps for specified layers of the model.

* plot_heatmaps(heatmaps): Plots and displays a grid of attention heatmaps.

```python
# run attention map generator
generator = AttentionMapGenerator(model_path)
```

## generate_heatmaps(self, img, layer_indices):
Generates attention heatmaps for specified layers of the model.

Args:
* img (numpy.ndarray): Input image for generating heatmaps.
* layer_indices (list): List of layer indices to generate heatmaps for.

Returns:
* list: List of attention heatmaps.

```python
# generate heatmaps for specific layer indices (e.g., layers 0 and 3)
layer_indices = [0, 3]
heatmaps = generator.generate_heatmaps(input_image, layer_indices)
```

## function plot_heatmaps(self, heatmaps):
Plots and displays a grid of attention heatmaps.

Args:
* heatmaps (list): List of attention heatmaps to be plotted.

```python
# plot the generated heatmaps
generator.plot_heatmaps(heatmaps)
```