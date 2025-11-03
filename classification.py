import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
def load_images_from_folder(folder, label):
    data = []
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # grayscale
            img = cv2.resize(img, (64, 64))              # resize to 64x64
            data.append((img, label))
    return data

cat_data = load_images_from_folder("dataset/cats", 0)
dog_data = load_images_from_folder("dataset/dogs", 1)
dataset = cat_data + dog_data

print("✅ Total images loaded:", len(dataset))
print("🚀 Training SVM classifier...")
model = SVC(kernel='linear')   # linear kernel works well for small datasets
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("🎯 Accuracy:", accuracy_score(y_test, y_pred))
def show_random_predictions():
    n_samples = min(5, len(X_test))
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    for i in indices:
        img = X_test[i].reshape(64, 64)
        pred_label = "Dog 🐶" if y_pred[i] == 1 else "Cat 🐱"
        actual_label = "Dog" if y_test[i] == 1 else "Cat"
        plt.imshow(img, cmap='gray')
        plt.title(f"Predicted: {pred_label} | Actual: {actual_label}")
        plt.axis('off')
        plt.show()

show_random_predictions()