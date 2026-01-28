from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
db = client["attendance_db"]

print("Databases:", client.list_database_names())
print("OK! Connected to MongoDB.")
