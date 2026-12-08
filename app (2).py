import streamlit as st
import numpy as np
import pickle as pkl
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50,preprocess_input
from tensorflow.keras.layers import GlobalMaxPool2D
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm
from PIL import Image
import os, zipfile

if not os.path.exists('images'):
    zipfile.ZipFile('images.zip').extractall('.')

Image_features = pkl.load(open('Images_features.pkl','rb'))
filenames = pkl.load(open('filenames.pkl','rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
model.trainable = False
model = tf.keras.models.Sequential([model, GlobalMaxPool2D()])

neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
neighbors.fit(Image_features)

def extract_features_from_images(img, model):
    img = img.convert("RGB").resize((224,224))
    img_array = np.array(img, dtype='float32')
    img_expand_dim = np.expand_dims(img_array, axis=0)
    img_preprocess = preprocess_input(img_expand_dim)
    result = model.predict(img_preprocess).flatten()
    norm_result = result/norm(result)
    return norm_result

st.title("Fashion Recommendation System")
st.write("Upload a fashion product image to see similar products:")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
file or st.stop()
img = Image.open(file)
st.image(img, caption='Uploaded Image', width=200)
input_image = extract_features_from_images(img, model)
distance,indices = neighbors.kneighbors([input_image])
st.write("Recommended products:")
st.image([filenames[i] for i in indices[0][1:6]], width=120)
