import cv2
import os
from pymongo import MongoClient

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["attendance_db"]
students_col = db["students"]

#Input student info 
student_id = input("Student ID (e.g., S001): ").strip()
name = input("Student Name: ").strip()
course = input("Course/Class: ").strip()

# Save dataset
save_dir = os.path.join("dataset", student_id)
os.makedirs(save_dir, exist_ok=True)

# Store student in MongoDB 
students_col.update_one(
    {"student_id": student_id},
    {"$set": {"student_id": student_id, "name": name, "course": course, "dataset_path": save_dir}},
    upsert=True
)

print(" Student saved to MongoDB. Now collecting face images...")

#  face detection
cap = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        count += 1
        cv2.imwrite(os.path.join(save_dir, f"{count}.jpg"), face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(frame, f"Images: {count}/20", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Register Student - Press Q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 20:
        break

cap.release()
cv2.destroyAllWindows()

print("Face data collected in:", save_dir)
