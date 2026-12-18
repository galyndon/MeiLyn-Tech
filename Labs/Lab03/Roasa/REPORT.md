# Lab 03: Transfer Learning for Image Classification

**Author:** Roasa, Andrei Joaquin

## 1. Objective

The objective of this laboratory activity is to apply transfer learning using a pretrained ResNet-18 model and compare its performance with a ResNet-18 model trained from scratch using the CIFAR-10 dataset.

## 2. Dataset

The CIFAR-10 dataset was used, containing 10 image classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

A balanced subset of 3,000 images was selected:
- Training set: 2,400 images
- Validation set: 600 images

Training images used random resized cropping and horizontal flipping. Validation images used resizing and center cropping.

## 3. Models

Two ResNet-18 models were compared:

- **Fine-tuned ResNet-18:** Initialized with pretrained ImageNet weights. Earlier layers were frozen while layer4 and the final classification layer were trained.
- **ResNet-18 from Scratch:** Initialized without pretrained weights, with all parameters trainable.

Both models were trained for 8 epochs using Adam with a learning rate of 0.001.

## 4. Results

| Model | Best Validation Accuracy | Trainable Parameters | Training Time |
|---|---:|---:|---:|
| Fine-tuned ResNet-18 | 74.83% | 8,398,858 | 53.21 seconds |
| ResNet-18 from Scratch | 35.67% | 11,181,642 | 76.55 seconds |

The fine-tuned model achieved a higher validation accuracy and shorter training time than the model trained from scratch.

## 5. Misclassification Analysis

Three misclassified validation images were examined using the fine-tuned model. These examples demonstrate that the model can still confuse visually similar CIFAR-10 categories. The actual and predicted labels are presented in `misclassified_images.png`.

## 6. Conclusion

The experiment demonstrates the advantage of transfer learning for image classification using a limited training dataset. The fine-tuned ResNet-18 achieved 74.83% validation accuracy, compared with 35.67% for the model trained from scratch.

The results suggest that pretrained ImageNet features provide a useful starting point, allowing the model to achieve better performance with fewer trainable parameters and less training time.

## 7. Files

- `learning_curves.png`
- `misclassified_images.png`
- `resnet18_finetuned.pth`
- `resnet18_scratch.pth`
- `summary_comparison.csv`
- `Lab03_Roasa.ipynb`