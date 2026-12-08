# SAR-NODE
SAR despeckling using neural ordinary differential equations

Published on: IGARSS 2025 - 2025 IEEE International Geoscience and Remote Sensing Symposium
# Abstract
Synthetic Aperture Radar (SAR) images have higher resolution and are widely used in practice. However, they are easily contaminated by speckle noise. While deeper networks have proven effective for despeckling, their increased number of learnable parameters can lead to over-fitting and necessitate larger datasets, which is problematic since SAR datasets are difficult to obtain. Additionally, existing deep learning models frequently lack interpretability, making their outputs unpredictable. To address these challenges, we propose the SAR-NODE despeckling model based on the neural ordinary differential equation (NODE) framework and wavelet transform. Firstly, the input image is transformed into the frequency domain to separate noise from image features. We then design two specialized denoising blocks using the NODE framework and the attention mechanism to process the low-frequency and high-frequency components separately, while also enhancing the model’s interpretability. Finally, an inverse transform is applied to recover the image to its original domain without any loss of information. Experiments on both synthetic and real SAR images demonstrate the superior performance of the SAR-NODE model, both quantitatively and qualitatively.

# Dataset
UC Merced Land-Use Dataset (21*70 for training, 21*15 for validation, 21*1 for test)

# Model
<img width="1729" height="918" alt="图片" src="https://github.com/user-attachments/assets/1497a0f6-eb56-4dda-8c14-e8c723f3281a" />

# Experiment result
<img width="965" height="380" alt="图片" src="https://github.com/user-attachments/assets/04d0f485-ecf0-468f-906f-b982597cb3c7" />
<img width="1863" height="435" alt="图片" src="https://github.com/user-attachments/assets/6b3eabae-dc40-479b-a1a2-abc5c020c0ae" />
