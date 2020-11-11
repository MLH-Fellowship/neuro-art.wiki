## About VGG

Working with Deep Neural Networks (DNNs) is a tricky business. This because, as the name suggests they are deep and contain 100s of layers packed with large amounts of Neurons. When we have numbers this large there are a few problems that might arise. One of them is the **vanishing gradient problem**.

### The Vanishing Gradient Problem
Remember, that a crucial part of DNNs to function effectively is the backpropagation algorithm which works by going from the output layer to the input layer, propagating the error gradient along the way.

Once the algorithm has computed the Gradient Descent (GD) of the cost function with regard to each parameter in the network, it uses these gradients to update each parameter with a GD step.

This is where a problem arises. As we know gradients often get smaller and smaller as the algorithm progresses down to the lower layers. Due to this GD updated layer leaves the lower layers connection weights virtually unchanged, and training never converges to a good solution.

This is what is known as a *vanishing gradient problem*.

### How did they counter VGP?
Throughout the 2010s decade, we saw the introduction of networks such as *ResNet*,*DenseNet*, and *VGG-Net*. For Neural Style Transfer we will be using VGG. So let's dive into it

### VGGNet

VGG stands for *Visual Geometry Group*. It consists of blocks where each block is composed of 2D Convolution and Max Pooling layers. VGGNet comes in two flavors, VGG16 and VGG19 (16 and 19 simply mean the number of layers in each of them)

In Convolutional Neural Network (CNN), as the number of layers increase, so does the ability of the model to fit more complex functions.

Therefore more number of layers can be considered to always be better in this case. But wait, if more layers is better why not VGG20 or VGG9000?
<p align="center">
<img src="https://media.tenor.com/images/24c1b839301931a963cea2b0249ae72c/tenor.gif">
</p>

Well, that's where the catch comes in. Remember, when we talked about the backpropagation algorithm and the vanishing gradient problem we know that the algorithm makes a small change to each weight in such a way that the loss of the model decreases. It does this by updating the weights such that it takes a step in the direction along which the loss decreases. **The direction is nothing but the gradient of this weight (with respect to the loss)**.

*Therefore remember, there is a cost to increasing the number of layers and unless you are good at identifying and tracking gradients, I wouldn't advise spending too much time on stacking more layers.*

For our project, we used a VGG-19 model implemented using `TensorFlow.keras`. Pre-trained models such as VGG19 are build using Transfer learning Techniques where the model uses pre-learned knowledge and applies it to a similar problem

### VGG-19 Architecture
One advantage of the VGG-19 model is that it can recognize low-level features using shallow(earlier) layers and high-level features using deeper layers.

<p align="center">
<img src="https://www.researchgate.net/profile/Clifford_Yang/publication/325137356/figure/fig2/AS:670371271413777@1536840374533/llustration-of-the-network-architecture-of-VGG-19-model-conv-means-convolution-FC-means.jpg" width="80%">
</p>


<p align="center">
<img src="https://pyimagesearch.com/wp-content/uploads/2018/08/neural_style_transfer_gatys.jpg" width="80%">
</p>

<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/VGG-Architecture.png">
</p>


## Cost Function 
If you're experienced with Deep Learning Algorithms you probably know the traditional roadmap for deploying simple DNN algorithms:
- You preprocess data
- You make a model
- Compile the model with respect to optimizers, loss functions and measuring metrics
- Train the model on your processed data.
- Save the trained and its weights.

By using Transfer learning we bypass most of these steps and jump to deployment. However, there is an extra add on we have to take into account of Neural Style Transfer to Function.

In NST the network weights and bias values are kept constant and an image is updated by changing/ modifying pixel values until the cost function is optimized (reducing the losses). Although this sounds oddly familiar to *training* a model, they are different. The process we follow for NST makes sure that the *content* in the content image and the *style* in the style image are present in the generated image. Otherwise, we would be getting an output image that has no relatable content to the original.



<p align="center">
<img src="https://raw.githubusercontent.com/MLH-Fellowship/neuro-art/main/assets/cost_function.png">
</p>