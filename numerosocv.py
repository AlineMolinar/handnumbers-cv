import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def contar_dedos(landmarks, hand_label):
    dedos = 0

    # POLEGAR 
    if hand_label == "Right":
        if landmarks[4].x < landmarks[3].x:
            dedos += 1
    else:  # Left
        if landmarks[4].x > landmarks[3].x:
            dedos += 1

    # OUTROS DEDOS 
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        if landmarks[tip].y < landmarks[pip].y:
            dedos += 1

    return dedos

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    numero = 0

    if result.multi_hand_landmarks:
        for i, hand_landmarks in enumerate(result.multi_hand_landmarks):
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_label = result.multi_handedness[i].classification[0].label
            numero = contar_dedos(hand_landmarks.landmark, hand_label)

            cv2.putText(
                frame,
                f"Hand: {hand_label}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

    cv2.putText(
        frame,
        f"Number: {numero}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 0),
        3
    )

    cv2.imshow("Deteccao de Numeros com a Mao", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()