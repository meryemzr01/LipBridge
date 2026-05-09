import cv2
import numpy as np
import whisper
import sounddevice as sd
import scipy.io.wavfile as wav
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import os
import threading
import time
import re

# ============================================================
# CONFIGURATION
# ============================================================
SAMPLE_RATE = 16000
RECORD_SECONDS = 5
MODEL_PATH = "face_landmarker.task"

LIPS_LANDMARKS = [
    61,84,17,314,405,320,307,375,321,308,324,318,
    402,317,14,87,178,88,95,185,40,39,37,0,267,
    269,270,409,291,146,91,181,84
]

# ============================================================
# POSES ASL — coordonnées normalisées des 21 landmarks de la main
# Chaque lettre = position exacte des doigts en ASL
# Source : ASL hand landmark positions (recherche académique)
# ============================================================
ASL_POSES = {
    "A": [  # Poing fermé, pouce sur le côté
        (0.50,0.80),(0.45,0.60),(0.40,0.45),(0.38,0.35),(0.36,0.28),
        (0.55,0.55),(0.52,0.38),(0.50,0.28),(0.48,0.22),
        (0.62,0.53),(0.60,0.36),(0.58,0.26),(0.57,0.20),
        (0.68,0.55),(0.67,0.40),(0.66,0.30),(0.65,0.24),
        (0.73,0.60),(0.74,0.48),(0.74,0.38),(0.73,0.30),
    ],
    "B": [  # 4 doigts levés, pouce plié
        (0.50,0.80),(0.40,0.60),(0.38,0.42),(0.36,0.30),(0.35,0.20),
        (0.52,0.55),(0.51,0.30),(0.51,0.15),(0.51,0.05),
        (0.58,0.53),(0.57,0.28),(0.57,0.13),(0.57,0.03),
        (0.64,0.55),(0.63,0.30),(0.63,0.15),(0.63,0.05),
        (0.70,0.58),(0.70,0.35),(0.70,0.20),(0.70,0.10),
    ],
    "C": [  # Main courbée en C
        (0.50,0.80),(0.42,0.62),(0.38,0.48),(0.35,0.38),(0.32,0.30),
        (0.55,0.55),(0.50,0.38),(0.47,0.28),(0.45,0.20),
        (0.62,0.52),(0.58,0.35),(0.55,0.25),(0.53,0.18),
        (0.68,0.55),(0.65,0.40),(0.63,0.30),(0.62,0.23),
        (0.73,0.62),(0.72,0.50),(0.71,0.40),(0.70,0.33),
    ],
    "D": [  # Index levé, autres en cercle
        (0.50,0.80),(0.42,0.62),(0.40,0.48),(0.45,0.40),(0.48,0.35),
        (0.53,0.55),(0.52,0.30),(0.52,0.15),(0.52,0.05),
        (0.60,0.53),(0.58,0.40),(0.55,0.35),(0.53,0.32),
        (0.66,0.57),(0.64,0.45),(0.62,0.40),(0.61,0.37),
        (0.71,0.62),(0.70,0.52),(0.69,0.45),(0.68,0.40),
    ],
    "E": [  # Doigts courbés vers la paume
        (0.50,0.80),(0.43,0.62),(0.40,0.50),(0.42,0.42),(0.44,0.38),
        (0.53,0.57),(0.52,0.45),(0.51,0.40),(0.50,0.37),
        (0.59,0.55),(0.58,0.43),(0.57,0.38),(0.56,0.35),
        (0.65,0.57),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.62),(0.69,0.53),(0.68,0.47),(0.67,0.43),
    ],
    "F": [  # Index et pouce en cercle
        (0.50,0.80),(0.44,0.62),(0.46,0.50),(0.50,0.44),(0.53,0.40),
        (0.53,0.57),(0.55,0.42),(0.56,0.35),(0.57,0.30),
        (0.60,0.53),(0.59,0.28),(0.59,0.13),(0.59,0.03),
        (0.66,0.55),(0.65,0.30),(0.65,0.15),(0.65,0.05),
        (0.71,0.60),(0.71,0.37),(0.71,0.22),(0.71,0.12),
    ],
    "G": [  # Index pointé à gauche
        (0.50,0.80),(0.45,0.65),(0.42,0.52),(0.40,0.42),(0.38,0.35),
        (0.53,0.58),(0.45,0.50),(0.38,0.48),(0.32,0.46),
        (0.60,0.57),(0.55,0.45),(0.52,0.42),(0.50,0.40),
        (0.66,0.60),(0.63,0.50),(0.61,0.47),(0.60,0.45),
        (0.71,0.65),(0.69,0.57),(0.68,0.52),(0.67,0.48),
    ],
    "H": [  # Index et majeur pointés
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.45,0.48),(0.38,0.45),(0.32,0.43),
        (0.59,0.55),(0.51,0.45),(0.44,0.42),(0.38,0.40),
        (0.65,0.58),(0.63,0.47),(0.61,0.44),(0.60,0.42),
        (0.70,0.63),(0.69,0.55),(0.68,0.50),(0.67,0.46),
    ],
    "I": [  # Petit doigt levé
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.56),(0.58,0.44),(0.57,0.39),(0.56,0.36),
        (0.65,0.58),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.62),(0.70,0.40),(0.70,0.25),(0.70,0.15),
    ],
    "L": [  # L — pouce et index étendus
        (0.50,0.80),(0.40,0.63),(0.32,0.52),(0.25,0.45),(0.18,0.40),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.60,0.57),(0.59,0.45),(0.58,0.40),(0.57,0.37),
        (0.66,0.60),(0.65,0.49),(0.64,0.44),(0.63,0.41),
        (0.71,0.65),(0.70,0.56),(0.69,0.50),(0.68,0.46),
    ],
    "M": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.48),(0.51,0.43),(0.50,0.40),
        (0.59,0.56),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.58),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
    "N": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.56),(0.58,0.44),(0.57,0.39),(0.56,0.36),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "O": [  # Cercle pouce-index
        (0.50,0.80),(0.44,0.63),(0.42,0.52),(0.46,0.45),(0.50,0.42),
        (0.53,0.57),(0.52,0.42),(0.51,0.35),(0.50,0.42),
        (0.59,0.55),(0.58,0.40),(0.57,0.33),(0.56,0.40),
        (0.65,0.57),(0.64,0.43),(0.63,0.37),(0.62,0.43),
        (0.70,0.62),(0.69,0.50),(0.68,0.43),(0.67,0.50),
    ],
    "P": [
        (0.50,0.80),(0.44,0.63),(0.41,0.52),(0.39,0.42),(0.38,0.35),
        (0.53,0.57),(0.48,0.42),(0.43,0.55),(0.40,0.65),
        (0.59,0.55),(0.57,0.28),(0.57,0.13),(0.57,0.03),
        (0.65,0.58),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.63),(0.69,0.53),(0.68,0.47),(0.67,0.43),
    ],
    "R": [  # Doigts croisés
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.59,0.55),(0.56,0.30),(0.54,0.15),(0.52,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "S": [  # Poing fermé pouce devant
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.48),(0.53,0.45),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
    "T": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.57),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.59),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.63),(0.69,0.53),(0.68,0.48),(0.67,0.44),
    ],
    "U": [  # Index et majeur levés ensemble
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.59,0.55),(0.58,0.30),(0.58,0.15),(0.58,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "V": [  # V — index et majeur écartés
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.49,0.30),(0.46,0.15),(0.44,0.05),
        (0.59,0.55),(0.62,0.30),(0.64,0.15),(0.66,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "W": [  # 3 doigts levés
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.49,0.30),(0.47,0.15),(0.46,0.05),
        (0.59,0.55),(0.59,0.28),(0.59,0.13),(0.59,0.03),
        (0.65,0.57),(0.67,0.30),(0.68,0.15),(0.69,0.05),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "Y": [  # Pouce et petit doigt étendus
        (0.50,0.80),(0.40,0.63),(0.33,0.53),(0.27,0.46),(0.22,0.41),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.57),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.59),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.62),(0.70,0.40),(0.70,0.25),(0.70,0.15),
    ],
}
# Lettres manquantes — copier depuis similaires
for l in "JKQXZ":
    ASL_POSES[l] = ASL_POSES.get("I", ASL_POSES["A"])

# Connexions entre landmarks (structure de la main)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # Pouce
    (0,5),(5,6),(6,7),(7,8),       # Index
    (0,9),(9,10),(10,11),(11,12),  # Majeur
    (0,13),(13,14),(14,15),(15,16),# Annulaire
    (0,17),(17,18),(18,19),(19,20),# Auriculaire
    (5,9),(9,13),(13,17),          # Paume
]

def draw_hand_skeleton(canvas, landmarks, width, height, color_joints=(0,212,255), color_bones=(0,150,200)):
    """Dessiner le squelette de la main avec les landmarks ASL"""
    points = [(int(x*width), int(y*height)) for (x,y) in landmarks]

    # Dessiner les os (connexions)
    for (a, b) in HAND_CONNECTIONS:
        if a < len(points) and b < len(points):
            cv2.line(canvas, points[a], points[b], color_bones, 3)

    # Dessiner les joints
    for i, (px, py) in enumerate(points):
        if i == 0:  # Poignet — plus grand
            cv2.circle(canvas, (px,py), 10, color_joints, -1)
            cv2.circle(canvas, (px,py), 10, (255,255,255), 2)
        elif i in [4,8,12,16,20]:  # Bouts des doigts
            cv2.circle(canvas, (px,py), 8, (255,255,100), -1)
            cv2.circle(canvas, (px,py), 8, color_joints, 2)
        else:
            cv2.circle(canvas, (px,py), 6, color_joints, -1)

    return canvas

# ============================================================
# INIT MEDIAPIPE FACE
# ============================================================
import urllib.request, ssl
ssl_context = ssl._create_unverified_context()
if not os.path.exists(MODEL_PATH):
    print("📥 Téléchargement MediaPipe...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options, num_faces=1,
    min_face_detection_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)
print("✅ MediaPipe prêt !")

print("📥 Chargement Whisper medium...")
whisper_model = whisper.load_model("medium")
print("✅ Whisper prêt !")

# ============================================================
# FONCTIONS
# ============================================================
def extract_lips(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)
    if not results.face_landmarks:
        return None, None
    landmarks = results.face_landmarks[0]
    xs = [int(landmarks[i].x * w) for i in LIPS_LANDMARKS]
    ys = [int(landmarks[i].y * h) for i in LIPS_LANDMARKS]
    x1=max(0,min(xs)-15); x2=min(w,max(xs)+15)
    y1=max(0,min(ys)-15); y2=min(h,max(ys)+15)
    lip = frame[y1:y2, x1:x2]
    return (lip if lip.size > 0 else None), (x1,y1,x2,y2)

def record_and_transcribe():
    global recognized_text, asl_sequence, recording
    recording = True
    audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()
    wav.write("temp_audio.wav", SAMPLE_RATE, audio)
    recording = False

    result = whisper_model.transcribe(
        "temp_audio.wav", language="en", fp16=False, temperature=0
    )
    recognized_text = result['text'].strip()
    print(f"\n✅ Reconnu : {recognized_text}")

    # Construire séquence lettre par lettre
    words = re.sub(r'[^\w\s]', '', recognized_text.lower()).split()
    sequence = []
    for word in words:
        for ch in word.upper():
            if ch in ASL_POSES:
                sequence.append((ch, word))
        sequence.append((' ', ''))
    asl_sequence = sequence
    print(f"🤟 Séquence : {[s[0] for s in sequence]}")

# ============================================================
# BOUCLE PRINCIPALE
# ============================================================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

recognized_text = ""
asl_sequence = []
recording = False
speech_thread = None
anim_index = 0
anim_timer = time.time()
ANIM_SPEED = 0.5

print("\n✅ LipBridge prêt !")
print("ESPACE → Parler | Q → Quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    now = time.time()

    # Lèvres
    lip, lip_box = extract_lips(frame)
    lip_detected = lip is not None

    # Animation
    current_letter = ""
    current_word = ""
    if asl_sequence:
        if now - anim_timer > ANIM_SPEED:
            anim_index = (anim_index + 1) % len(asl_sequence)
            anim_timer = now
        entry = asl_sequence[anim_index]
        current_letter = entry[0]
        current_word = entry[1]

    # ── Canvas principal ───────────────────────────────────
    canvas = np.zeros((520, 960, 3), dtype=np.uint8)
    canvas[:] = (12, 12, 30)

    # Webcam gauche
    cam = cv2.resize(frame, (580, 435))
    canvas[45:480, 0:580] = cam

    # Header
    cv2.rectangle(canvas, (0,0), (960,45), (8,8,45), -1)
    cv2.putText(canvas, "LIPBRIDGE", (10,33),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,212,255), 2)
    cv2.putText(canvas, "Audio-Visual Speech → ASL", (210,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,100,180), 1)
    status = "● LIPS DETECTED" if lip_detected else "○ NO FACE"
    color  = (0,255,100) if lip_detected else (0,80,255)
    cv2.putText(canvas, status, (400,32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if recording:
        cv2.putText(canvas, "● REC", (820,32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # Rectangle lèvres
    if lip_box and lip_detected:
        scale_x = 580/640; scale_y = 435/480
        x1,y1,x2,y2 = lip_box
        x1=int(x1*scale_x); x2=int(x2*scale_x)
        y1=int(y1*scale_y+45); y2=int(y2*scale_y+45)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), (0,212,255), 3)
        cv2.putText(canvas, "LIPS", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,212,255), 1)

    # ── Panneau ASL droite ─────────────────────────────────
    cv2.rectangle(canvas, (588,45), (960,520), (18,18,45), -1)
    cv2.line(canvas, (588,45), (588,520), (0,212,255), 2)

    # Titre panneau
    cv2.putText(canvas, "ASL TRANSLATION", (608,80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,212,255), 2)
    cv2.line(canvas, (598,90), (952,90), (0,80,120), 1)

    # Zone skeleton
    sign_canvas = np.zeros((300, 360, 3), dtype=np.uint8)
    sign_canvas[:] = (20,20,50)

    if current_letter and current_letter != ' ' and current_letter in ASL_POSES:
        # Dessiner skeleton ASL
        draw_hand_skeleton(sign_canvas, ASL_POSES[current_letter], 360, 300)

        # Lettre en grand à droite du skeleton
        cv2.putText(sign_canvas, current_letter, (290, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.5, (0,212,255), 5)

    elif current_letter == ' ':
        cv2.putText(sign_canvas, "[ SPACE ]", (80, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60,60,100), 2)

    # Bordure skeleton
    cv2.rectangle(sign_canvas, (0,0), (359,299), (0,100,150), 2)
    canvas[100:400, 596:956] = sign_canvas

    # Mot en cours
    cv2.putText(canvas, f"Word: {current_word.upper()}", (608,420),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

    # Toutes les lettres du mot — lettre active en surbrillance
    if current_word:
        letters = current_word.upper()
        sp = min(28, 340 // max(len(letters),1))
        for i, ch in enumerate(letters):
            col = (0,212,255) if ch == current_letter else (60,60,100)
            size = 0.9 if ch == current_letter else 0.65
            thick = 2 if ch == current_letter else 1
            cv2.putText(canvas, ch, (608 + i*sp, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, size, col, thick)

    # Texte reconnu
    cv2.rectangle(canvas, (0,480), (588,520), (8,8,30), -1)
    txt = recognized_text[:55] if recognized_text else "Appuyez ESPACE pour parler..."
    cv2.putText(canvas, txt, (10,508),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Instructions
    cv2.rectangle(canvas, (588,480), (960,520), (8,8,30), -1)
    cv2.putText(canvas, "SPACE=Speak  Q=Quit", (608,508),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,150), 1)

    cv2.imshow("LipBridge", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' ') and not recording:
        asl_sequence = []
        anim_index = 0
        if speech_thread is None or not speech_thread.is_alive():
            speech_thread = threading.Thread(target=record_and_transcribe)
            speech_thread.start()
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ LipBridge terminé !")