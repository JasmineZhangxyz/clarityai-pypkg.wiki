# clarityai-pypkg wiki!

ClarityAI is a Python package designed to empower machine learning practitioners with a range of interpretability methods to enhance the transparency and explainability of their CNN models. Currently, ClarityAI can calculate attention and saliency maps.

## Getting Started

Prerequisites: Python 3.6 or higher

You can install ClarityAI using pip:
```
pip install clarityai
```

Once installed, you can import ClarityAI and start using its features:

```python
import clarityai
```

## Example Usage
For specific examples of how to use ClarityAI's functions, please refer [here](https://github.com/JasmineZhangxyz/clarityai-pypkg/blob/main/examples/example.ipynb).

## Functions and Classes
For full documentation on functions and classes, please refer to __ and __.

### class AttentionMapGenerator:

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

### generate_heatmaps(self, img, layer_indices):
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

### function plot_heatmaps(self, heatmaps):
Plots and displays a grid of attention heatmaps.

Args:
* heatmaps (list): List of attention heatmaps to be plotted.

```python
# plot the generated heatmaps
generator.plot_heatmaps(heatmaps)
```

### class SaliencyMapGenerator:
Creates saliency maps for a CNN.

Attributes:
* model (tf.keras.Model): The loaded CNN model used for generating a saliency map.

Methods:
* __init__(model_path): Initializes the SaliencyMapGenerator with a pre-trained CNN model.

* generate_saliency_map(img): Generates a saliency map for the input image.

```python
# run saliency map generator
saliency_map_generator = SaliencyMapGenerator(model_path)
```

### generate_saliency_map(self, img):
Generates a saliency map for the input image.

Args:
* img (numpy.ndarray): Input image as a NumPy array.

Returns: None

```python
# generate and display the saliency map for the input image
saliency_map_generator.generate_saliency_map(input_image)
```