from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
db = client["deepshield"]

users_collection = db["users"]