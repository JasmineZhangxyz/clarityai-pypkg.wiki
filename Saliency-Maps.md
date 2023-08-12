# class SaliencyMapGenerator:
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

## generate_saliency_map(self, img):
Generates a saliency map for the input image.

Args:
* img (numpy.ndarray): Input image as a NumPy array.

Returns: None

```python
# generate and display the saliency map for the input image
saliency_map_generator.generate_saliency_map(input_image)
```