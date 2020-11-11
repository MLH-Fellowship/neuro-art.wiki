## About VGG

Working with Deep Neural Networks (DNNs) is tricky business. This because, as the name suggests they are deep and contain 100s of layers packed with large amounts of Neurons. When we have numbers this large there are a few problems that might arise. One of them is the **vanishing gradient problem**.

### The Vanishing Gradient Problem
Remember, that a crucial part of DNNs to function effectively is the backprogagration algorithm which works by going from the output layer to the input layer, propagating the error gradient along the way.

Once the algorithm has computed the Gradient Descent (GD) of the cost function with regard to each parameter in the network, it uses these gradients to update each parameter with a GD step.

This is where a problem arises. As we know gradients often get smaller and smaller as the algorithm progresses down to the lower layers. Due to this GD updated layer leaves the lower layers connection weights virtually unchanged, and training never converges to a good solution.

This is what is known as a *vanishing gradients problem*.

### How did they counter VGP?
Throughout the 2010s decade we saw the introduction of networks such as *ResNet*,*DenseNet*, and *VGG-Net*. For Neural Style Transfer we will be using VGG. So lets dive into it

### VGGNet

VGG stands for *Visual Geometry Group*. It consists of blocks where each block is composed of 2D Convlution and Max Pooling layers. VGGNet comes in two flavors, VGG16 and VGG19 (16 and 19 simply mean the number of layers in each of them)

In Convolutional Neural Network (CNN), as the number of layers increase, so does the ability of the model to fit more complex functions.

Therefore more number of layers can be considered to always be better in this case. But wait, if more layers is better why not VGG20 or VGG9000?
<p align="center">
<img src="https://media.tenor.com/images/24c1b839301931a963cea2b0249ae72c/tenor.gif">
</p>

Well thats where the catch comes in. Remember, when we talked about backpropagation algorithm and the vanishing gradient problem we know that the algorithm makes a small change to each weight in such a way that the loss of the model decreases. It does this by updating the weights such that it takes a step in the direction along which the loss decreases. **The direction is nothing but the gradient of this weight (with respect to the loss)**.

*Therefore remember, there is a cost to increasing the number of layers and unless you are good at identifying and tracking gradients, I wouldn't advise spending to much time on stacking more layers.*

For our project we used a VGG-19 model implemented using `TensorFlow.keras`. Pre-trained models such as VGG19 are build using Transfer learning Techniques where the model uses pre-learned knowledge and applies it to a similar problem

### VGG-19 Architecture
One advatanges of the VGG-19 model is that it can recognize low-level features using shallow(earlier) layers and high-level features using deeper layers.

<p align="center">
<img src="https://www.researchgate.net/profile/Clifford_Yang/publication/325137356/figure/fig2/AS:670371271413777@1536840374533/llustration-of-the-network-architecture-of-VGG-19-model-conv-means-convolution-FC-means.jpg">
</p>


<p align="center">
<img src="https://pyimagesearch.com/wp-content/uploads/2018/08/neural_style_transfer_gatys.jpg">
</p>


### Architecture

<p align="center">
<img src="https://pluralsight2.imgix.net/guides/17669ed4-de59-4c6f-a754-c1c6e7aec7bd_3.jpg">
</p>
