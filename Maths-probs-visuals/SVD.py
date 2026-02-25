import pandas as pd 
from scipy.linalg import svd
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def image_resizer(image_path, k_singular_value):
    img = Image.open(image_path).convert('L')  # Convert to grayscale
    A = np.array(img)
    U, S, Vt = svd(A)
    U_k = U[:, :k_singular_value]
    S_k = np.diag(S[:k_singular_value])
    Vt_k = Vt[:k_singular_value,:]
    A_compressed = np.dot(U_k, np.dot(S_k,Vt_k))
    return A,A_compressed

original , compressed = image_resizer('images/image.png',20)

# Visualization

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)

plt.title("Original Matrix (High Dim)")

plt.imshow(original, cmap='gray')



plt.subplot(1, 2, 2)

plt.title("Compressed (SVD with k=20)")

plt.imshow(compressed, cmap='gray')

plt.show()