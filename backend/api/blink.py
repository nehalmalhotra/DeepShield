import numpy as np

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_indices):
    points = [landmarks[i] for i in eye_indices]

    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    return (A + B) / (2.0 * C)


def get_blink_rate(frame):
    import cv2
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(static_image_mode=True) as face_mesh:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return 0.0

        landmarks = results.multi_face_landmarks[0].landmark
        h, w, _ = frame.shape

        coords = [(int(l.x * w), int(l.y * h)) for l in landmarks]

        left_ear = eye_aspect_ratio(coords, LEFT_EYE)
        right_ear = eye_aspect_ratio(coords, RIGHT_EYE)

        ear = (left_ear + right_ear) / 2.0

        # simple threshold
        if ear < 0.2:
            return 1.0   # blink detected
        else:
            return 0.0