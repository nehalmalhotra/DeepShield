def get_face_encoding(image):
    import face_recognition

    encodings = face_recognition.face_encodings(image)
    if len(encodings) == 0:
        return None
    return encodings[0]