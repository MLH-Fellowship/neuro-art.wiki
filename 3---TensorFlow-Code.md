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

For this implementation, we kept the `max_dim` as `512`. We also scaled the image with respect to the `max_dim/long_dim` where `long_dim` is the longest dimension of the image.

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
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/Style_Content.png">
</p>

This part is more for general observation and is not executed in the `nst.py` file.


## Intermediate Layers for Style and Content

Now that we have our style and the content image selected and verified, the next step is to identify the style and content layers that we'll use. These layers will **Convolutional** layers selected from the VGG Architecture.

***For the content layer***
```python
content_layers = ['block5_conv2'] 
```
**Remember**: Deeper layers in the network capture the objects and their arrangement in the input images, these features are complex and difficult to extract. It is near the final layers of the **Convolutional Neural Network** (CNN) that the best features are found.

***For the style layers***
```python
style_layers = ['block1_conv1','block2_conv1','block3_conv1','block4_conv1','block5_conv1']
```
We will use the first convolutional layer in each block of layers (block 1 to 5). CNN's keep learning features as they go. Different patterns are detected for every layer. For example, for our approach, the starting layers will detect simple diagonal lines, first layer edges, and later on, other patterns.


## Building the Model
We will write a function which extracts the VGG model with respect  to the layers we have identified
```python

def vgg_layers(layer_names):
  vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
  vgg.trainable = False
  
  tf_outs = [vgg.get_layer(layer).output for layer in layer_names]

  model = tf.keras.Model([vgg.input], tf_outs)
  return model

style_extractor = vgg_layers(style_layers)
style_outputs = style_extractor(style_image*255)
```

Now our model is ready to combine the art piece with our selected image.


## Building a Model For Style and Content


```python
class StyleContentModel(tf.keras.models.Model):
  def __init__(self, style_layers, content_layers):
    super(StyleContentModel, self).__init__()
    self.vgg =  vgg_layers(style_layers + content_layers)
    self.style_layers = style_layers
    self.content_layers = content_layers
    self.num_style_layers = len(style_layers)
    self.vgg.trainable = False

  def call(self, inputs):
    "Expects float input in [0,1]"
    inputs = inputs*255.0
    preprocessed_input = tf.keras.applications.vgg19.preprocess_input(inputs)
    outputs = self.vgg(preprocessed_input)
    style_outputs, content_outputs = (outputs[:self.num_style_layers], 
                                      outputs[self.num_style_layers:])

    style_outputs = [gram_matrix(style_output)
                     for style_output in style_outputs]

    content_dict = {content_name:value 
                    for content_name, value 
                    in zip(self.content_layers, content_outputs)}

    style_dict = {style_name:value
                  for style_name, value
                  in zip(self.style_layers, style_outputs)}
    
    return {'content':content_dict, 'style':style_dict}

extractor = StyleContentModel(style_layers, content_layers)
results = extractor(tf.constant(content_image))
```
When called on an image, this model returns the gram matrix (style) of the `style_layers` and content of the `content_layers`


## Set style and Content target values
```python
style_targets = extractor(style_image)['style']
content_targets = extractor(content_image)['content']
```

The `tf.variables` are used to assign biases and weights throughout the training session. These weights are then used for optimization. They are initialized with the content image.

Note: `tf.variable` and the content image are the same size.
```python
image = tf.Variable(content_image)
```

Since this is a float image, define a function to keep the pixel values between 0 and 1:

```python
def clip_0_1(image):
  return tf.clip_by_value(image, clip_value_min=0.0, clip_value_max=1.0)
```

## Setting variables and weights
Set the variables for the Adam optimizer. 
```python
opt = tf.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)
```
**Note**: People also prefer using the `L-BFGS-B` optimizer which is available as part of the `scipy` library. You can find more information about it [here](https://en.wikipedia.org/wiki/Limited-memory_BFGS).

```python
style_weight=1e-2
content_weight=1e4
```

Next, we call the loss function we defined in the previous [page](https://github.com/MLH-Fellowship/neuro-art/wiki/2-Neural-Style-Transfer-concepts).

```python
@tf.function()
def train_step(image):
  with tf.GradientTape() as tape:
    outputs = extractor(image)
    loss = style_content_loss(outputs)
    loss += total_variation_weight*tf.image.total_variation(image)

  grad = tape.gradient(loss, image)
  opt.apply_gradients([(grad, image)])
  image.assign(clip_0_1(image))
```

To run a test and see the output simply run 
```python
train_step(image)
tensor_to_image(image)
```


For longer optimization try:
```python
import time
start = time.time()

epochs = 10
steps_per_epoch = 100
total_variation_weight=30
step = 0
for n in range(epochs):
  for m in range(steps_per_epoch):
    step += 1
    train_step(image)
    print(".", end='')
  display.clear_output(wait=True)
  display.display(tensor_to_image(image))
  print("Train step: {}".format(step))
  
end = time.time()
print("Total time: {:.1f}".format(end-start))
```

Lastly, Save the results.