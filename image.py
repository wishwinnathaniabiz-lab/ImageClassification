#
# Automatic Classifier: Cats, Dogs & Fruits
# Thania
#

import os
import shutil
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

# Paths
input_folder = 'images'
cat_folder   = 'images/cats'
dog_folder   = 'images/dogs'
fruits_folder = 'images/fruits'

# Pastikan folder tujuan ada
os.makedirs(cat_folder, exist_ok=True)
os.makedirs(dog_folder, exist_ok=True)
os.makedirs(fruits_folder, exist_ok=True)

# Load pre-trained model
model = ResNet50(weights='imagenet')

# Keywords untuk matching
cat_keywords = ['cat', 'tiger', 'lion', 'cheetah', 'leopard', 'lynx', 'cougar', 'persian', 'siamese']
dog_keywords = ['dog', 'hound', 'beagle', 'pug', 'retriever', 'shepherd', 'terrier', 'shih', 'chihuahua', 'husky', 'corgi', 'toy_poodle', 'pembroke', 'teddy']
fruits_keywords = ['apple', 'banana', 'orange', 'pineapple', 'lemon', 'strawberry', 'granny', 'berry', 'peach', 'mango']

# Function classify
def classify_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    
    preds = model.predict(x)
    return decode_predictions(preds, top=1)[0][0][1].lower()  # lowercase

# Loop semua gambar
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        clean_name = filename.strip()
        img_path = os.path.join(input_folder, filename)
        
        classification = classify_image(img_path)
        print(f'{clean_name}: Predicted -> {classification}')
        
        # Match dengan keyword
        if any(kw in classification for kw in cat_keywords):
            shutil.move(img_path, os.path.join(cat_folder, clean_name))
            print(f'{clean_name} moved to {cat_folder}')
        elif any(kw in classification for kw in dog_keywords):
            shutil.move(img_path, os.path.join(dog_folder, clean_name))
            print(f'{clean_name} moved to {dog_folder}')
        elif any(kw in classification for kw in fruits_keywords):
            shutil.move(img_path, os.path.join(fruits_folder, clean_name))
            print(f'{clean_name} moved to {fruits_folder}')
        else:
            print(f'{clean_name} not classified.')

print('All images processed!')
