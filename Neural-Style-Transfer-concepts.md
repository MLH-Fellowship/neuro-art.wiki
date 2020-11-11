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
This loss function measures how different the generated image is from the style image. It's not as simple as the content loss and requires more mathematical intuition. 
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/style_loss.png">
</p>

This is where the gram matrix comes in.


## Gram Matrix

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/gram_matrix.png">
</p>

### Equation
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/gram_equation.png">
</p>

### Total Loss
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/total_loss.png">
</p>

### Total Variation Loss
<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/variation_loss.png">
</p>