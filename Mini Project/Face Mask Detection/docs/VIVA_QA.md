# Viva Q&A — Face Mask Detection
**Q1. What is a Haar Cascade?** An object detection algorithm trained with AdaBoost over rectangular Haar-like intensity features.
**Q2. Why use HSV instead of RGB for mask/skin analysis?** HSV separates Hue (color) from Value (lighting brightness), making skin/fabric ratios more robust under varying illumination.
**Q3. How can this be upgraded for production?** Replace the HSV ROI classifier with a fine-tuned MobileNetV2 or YOLOv8-face model.
