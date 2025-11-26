import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps
import os
import cv2
import numpy as np


class MNIST_Dataset(Dataset):
    def __init__(self, root, train = True, transform=None):
        self.roof = root
        self.transform = transform
        self.image_paths = []
        self.label_paths = []
        if train:
            data_path = os.path.join(root, 'train')
        else:
            data_path = os.path.join(root, 'val')
        self.categories = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9','Circle','Square','Triangle']

        for i, category in enumerate(self.categories):
            category_path = os.path.join(data_path, category)
            for img_name in os.listdir(category_path):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(category_path, img_name))
                    self.label_paths.append(i)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, x):
        img_path = self.image_paths[x]
        label = self.label_paths[x]
        image = Image.open(img_path).convert('L')  # Convert to grayscale 
        bg_pixel = image.getpixel((0, 0))
        # Nếu nền sáng (> 127), đảo ngược ảnh
        if bg_pixel > 127:
            image = ImageOps.invert(image)
        
        # 3. Apply transform
        if self.transform:
            image = self.transform(image)      
        return image, label
    
if __name__ == "__main__":
    d = MNIST_Dataset(root='C:/Users/OS/Downloads/MNIST-xl -final/MNIST-xl -fi/MNIST-xl/MNIST/Data', train=True)
    print(f"Dataset size: {len(d)}")
    index = 20
    image, label = d.__getitem__(index)
    print(f"Image size: {image.size}, Label: {label}")
    print(np.array(image).shape) # - (H, W, C) -> image.size = (W, H)
    print(label)
    image.show()