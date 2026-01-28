import cv2
from datetime import datetime
from pymongo import MongoClient

# MongoDB 
client = MongoClient("mongodb://localhost:27017/")
db = client["attendance_db"]
students_col = db["students"]
attendance_col = db["attendance"]

# model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# label map
label_map = {}
with open("trainer/labels.txt", "r", encoding="utf-8") as f:
    for line in f:
        k, v = line.strip().split(",", 1)
        label_map[int(k)] = v

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
CONF_THRESHOLD = 60
marked_today = set()

today = datetime.now().strftime("%Y-%m-%d")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, conf = recognizer.predict(face)
        student_id = label_map.get(label, None)

        if student_id and conf < CONF_THRESHOLD:
            student = students_col.find_one({"student_id": student_id})
            name = student["name"] if student else student_id

            # mark once per day
            key = (student_id, today)
            if key not in marked_today:
                now = datetime.now()
                attendance_col.insert_one({
                    "student_id": student_id,
                    "name": name,
                    "date": today,
                    "time": now.strftime("%H:%M:%S")
                })
                marked_today.add(key)

            text = f"{name}"
        else:
            text = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Attendance - Press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Attendance saved to MongoDB.")
