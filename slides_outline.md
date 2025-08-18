# 5-Slide Presentation Outline

**Slide 1 – Problem & Dataset**
- Goal: Build an image recognizer (CIFAR-10).
- Dataset: 60k images (32x32x3), 10 classes.

**Slide 2 – Approach**
- Baseline CNN (3 conv blocks).
- Augmentation (flip/rotate/shift).
- Metrics tracked: accuracy, loss.

**Slide 3 – Results (Baseline)**
- Best val acc: ___%
- Confusion matrix highlights.

**Slide 4 – Transfer Learning**
- MobileNetV2 (ImageNet) + fine-tuning.
- Accuracy boost vs baseline: ___pp.

**Slide 5 – Takeaways & Next**
- What worked: augmentation, fine-tuning.
- Next: more epochs, MixUp/CutMix, EfficientNet.
