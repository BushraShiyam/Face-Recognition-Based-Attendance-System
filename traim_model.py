import cv2
import numpy as np
import os
from pymongo import MongoClient

#MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["attendance_db"]
students_col = db["students"]

#LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}   # numeric_label -> student_id
current_label = 0

# Get students from DB
students = list(students_col.find({}))

for s in students:
    student_id = s["student_id"]
    folder = s["dataset_path"]

    if not os.path.exists(folder):
        continue

    label_map[current_label] = student_id

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (200, 200))
        faces.append(img)
        labels.append(current_label)

    current_label += 1

recognizer.train(faces, np.array(labels))

os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/trainer.yml")

with open("trainer/labels.txt", "w", encoding="utf-8") as f:
    for k, v in label_map.items():
        f.write(f"{k},{v}\n")

print(" Model trained and saved.")
