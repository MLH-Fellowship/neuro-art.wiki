In the previous [page](https://github.com/MLH-Fellowship/neuro-art/wiki/VGG-Neural-Network), we discussed loss function towards the end. In Deep Learning a common practice is to have only one Loss function which measures the performance of our model while it's being trained and evaluated. In Neural Style Transfer, however, we are generating a new image from two given images, therefore in order to produce good results we need more loss functions. 
This is where the following come in:
- Content Loss
- Style Loss
- Variation Loss

The equations in this page were taken from the [Gatsy et al.](https://arxiv.org/pdf/1508.06576.pdf) paper

## Content Loss

So what is a content loss, from the name **content** we know that it is related to the content image. In simple terms, it measures how far the features of the content image from the target image. It does this by calculating the Euclidean distance (the farther the more distinct).

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/content_loss.png">
</p>

## Style Loss
This loss function measures how different the generated image is from the style image. It's not as simple as the content loss and requires more mathematical intuition. The problem is to produce an image that contains the style as in the style image.
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/style_loss.png">
</p>

This is where the gram matrix comes in.

Before diving into the gram matrix let's understand a simple mathematical concept.
**Dot product**. The dot product of two vectors can be written as `a.b`. A dot product of two vectors is simply the sum of products of respective coordinates.**So why is this important?** Well in a more intuitive way ***dot products can be seen as checking how similar two vectors are.*** The more similar they are, the lesser the angle between them. So an increase in similarity means a larger dot product.

## Gram Matrix

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/gram_matrix.png">
</p>

Now that we understand what dot-product is, you might wonder what is the use of it

>Consider two vectors(more specifically 2 flattened feature vectors from a convolutional feature map of depth C) representing features of the input space, and their dot product gives us the information about the relation between them. The lesser the product the more different the learned features are and the greater the product, the more correlated the features are. In other words, the lesser the product, the lesser the two features co-occur and the greater it is, the more they occur together. This in a sense gives information about an image’s style(texture) and zero information about its spatial structure since we already flatten the feature and perform dot product on top of it.

Now take all C feature vectors(flattened) from a convolutional feature map of depth C and compute the dot product with every one of them(including with a feature vector itself). The result is the Gram Matrix(of size CxC).

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/gram_equation.png">
</p>

```python
def gram_matrix(input_tensor):
  result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
  input_shape = tf.shape(input_tensor)
  num_locations = tf.cast(input_shape[1]*input_shape[2], tf.float32)
  return result/(num_locations)
```

### Equation
The GM helps you find how similar Fik is to Fjk. If the dot product is large, they are highly similar.Finally, total loss will minimize the weighted average.



### Total Loss
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/total_loss.png">
</p>

Gram Matrix is only concerned with whether the stylish features are present in image weights, textures, and shapes. Hence, it is the best choice. The Gram Matrix G is the set of vectors in a matrix of dot products. For a particular layer, the diagonal elements of the matrix will find how active the filter is. An active filter will help the model find wether it contains more horizontal lines, vertical lines, or textures.

### Total Variation Loss

Variation loss was introduced to avoid highly noisy outputs and overly pixelated results. The main purpose of variation loss is to maintain smoothness and spatial continuity. 
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/variation_loss.png">
</p>


## Style Content-Loss Function
```python
def style_content_loss(outputs):
    style_outputs = outputs['style']
    content_outputs = outputs['content']
    style_loss = tf.add_n([tf.reduce_mean((style_outputs[name]-style_targets[name])**2) 
                           for name in style_outputs.keys()])
    style_loss *= style_weight / num_style_layers

    content_loss = tf.add_n([tf.reduce_mean((content_outputs[name]-content_targets[name])**2) 
                             for name in content_outputs.keys()])
    content_loss *= content_weight / num_content_layers
    loss = style_loss + content_loss
    return loss
```