import os


# Keep backend tests isolated from any developer-provided Atlas URI.
os.environ["APP_ENV"] = "development"
os.environ["MONGO_URI"] = "disabled-for-tests"
os.environ["MONGO_ALLOW_IN_MEMORY_FALLBACK"] = "true"
# Never append test rows to the real verification CSV under backend/logs/.
os.environ["DEEPSHIELD_VERIFICATION_CSV"] = "false"
