In this section, we will be examining the implemented code in the [`nst.py`]() file.


Before we give our image to our model, we need to pre-process it, this is to make sure that the input format suits the VGG model (in order to get a good output).

When working with large image datasets it is often common practice to store them as Tensor (or NumPy array) formats in order to use up less space and preserve the image quality. At the same time, a VGG Model outputs a Tensor therefore we would have to convert it to an image once the Style Transfer is complete. For that we used the following function:

```python
import numpy as np
import PIL.Image
def tensor_to_image(tf_input):
  tf_input = tf_input*255
  tf_input = np.array(tf_input, dtype=np.uint8)
  if np.ndim(tf_input)>3:
    assert tf_input.shape[0] == 1
    tf_input = tf_input[0]
  return PIL.Image.fromarray(tf_input)
```

## Visualizing our input before Style Transfer

For this implementation, we kept the `max_dim` as `512`. We also scaled the image with respect to the `max_dim/long_dim` where `long_dim` is the longest dimension of the image

```python
import matplotlib.pyplot as plt
def imshow(image,title=None):
  print(image.shape)
  if len(image.shape) >3:
    image = tf.squeeze(image,axis=0)

  plt.imshow(image)
  if title:
    plt.title(title)

target_img_path = load_img(target_image_path)
style_reference_image_path = load_img(style_reference_image_path)

plt.subplot(1,2,1)
imshow(target_image_path,'Content-Image')

plt.subplot(1,2,2)
imshow(style_reference_image_path,'Style-Image')
```

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/tensorflow-model/assets/Style_Content.png">
</p>

This part is more for general observation and is not executed in the `nst.py` file.


## Intermediate Layers for Style and Content


