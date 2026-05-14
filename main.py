# =========================================
# AI FACE RECOGNITION PROJECT
# =========================================

import cv2
import face_recognition
import numpy as np
import os
import time
from datetime import datetime

# =========================================
# IMAGE FOLDER
# =========================================

path = "Images"

images = []
classNames = []

myList = os.listdir(path)

for cl in myList:

    curImg = cv2.imread(f"{path}/{cl}")

    if curImg is not None:

        images.append(curImg)

        classNames.append(
            os.path.splitext(cl)[0]
        )

print(classNames)

# =========================================
# FACE ENCODING
# =========================================

def findEncodings(images):

    encodeList = []

    for img in images:

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        encode = face_recognition.face_encodings(img)[0]

        encodeList.append(encode)

    return encodeList


# =========================================
# ATTENDANCE
# =========================================

def markAttendance(name):

    with open("Attendance.csv", "a+") as f:

        f.seek(0)

        myDataList = f.readlines()

        nameList = []

        for line in myDataList:

            entry = line.split(",")

            nameList.append(entry[0])

        if name not in nameList:

            now = datetime.now()

            dtString = now.strftime("%H:%M:%S")

            f.writelines(f"\n{name},{dtString}")


encodeListKnown = findEncodings(images)

print("ENCODING COMPLETE")

# =========================================
# WEBCAM
# =========================================

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

width = 1280
height = 720

scan_y = 0
direction = 1

# =========================================
# MAIN LOOP
# =========================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.resize(frame, (width, height))

    frame = cv2.flip(frame, 1)

    # DARK OVERLAY

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, height),
        (0, 0, 0),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.25,
        frame,
        0.75,
        0
    )

    # FACE DETECTION

    imgS = cv2.resize(
        frame,
        (0, 0),
        None,
        0.25,
        0.25
    )

    imgS = cv2.cvtColor(
        imgS,
        cv2.COLOR_BGR2RGB
    )

    facesCurFrame = face_recognition.face_locations(imgS)

    encodesCurFrame = face_recognition.face_encodings(
        imgS,
        facesCurFrame
    )

    # OUTER BORDER

    border_color = (255, 180, 0)

    cv2.rectangle(
        frame,
        (20, 20),
        (width - 20, height - 20),
        border_color,
        2
    )

    # PROJECT TEXT

    cv2.putText(
        frame,
        "AI FACE RECOGNITION PROJECT",
        (40, 60),
        cv2.FONT_HERSHEY_DUPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "FACE RECOGNITION ACTIVE",
        (40, 100),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "SCANNING...",
        (40, 140),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    # TIME

    current_time = time.strftime(
        "%d-%m-%Y  %H:%M:%S"
    )

    cv2.putText(
        frame,
        current_time,
        (40, height - 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # FACE MATCHING

    for encodeFace, faceLoc in zip(
            encodesCurFrame,
            facesCurFrame):

        matches = face_recognition.compare_faces(
            encodeListKnown,
            encodeFace
        )

        faceDis = face_recognition.face_distance(
            encodeListKnown,
            encodeFace
        )

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:

            name = classNames[
                matchIndex
            ].upper()

            y1, x2, y2, x1 = faceLoc

            y1, x2, y2, x1 = (
                y1 * 4,
                x2 * 4,
                y2 * 4,
                x1 * 4
            )

            # BIG BOX

            padding = 50

            x1 -= padding
            y1 -= padding

            x2 += padding
            y2 += padding

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(width, x2)
            y2 = min(height, y2)

            # FACE RECTANGLE

            color = (255, 180, 0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # SCAN LINE

            scan_y += direction * 8

            if scan_y > (y2 - y1):
                direction = -1

            if scan_y < 0:
                direction = 1

            line_y = y1 + scan_y

            cv2.line(
                frame,
                (x1, line_y),
                (x2, line_y),
                (255, 255, 255),
                2
            )

            # TARGET DOT

            centerX = (x1 + x2) // 2
            centerY = (y1 + y2) // 2

            cv2.circle(
                frame,
                (centerX, centerY),
                6,
                (0, 0, 255),
                -1
            )

            # NAME BOX

            cv2.rectangle(
                frame,
                (x1, y2 - 40),
                (x2, y2),
                color,
                cv2.FILLED
            )

            cv2.putText(
                frame,
                name,
                (x1 + 15, y2 - 10),
                cv2.FONT_HERSHEY_DUPLEX,
                0.9,
                (0, 0, 0),
                2
            )

            # SUCCESS STATUS

            cv2.putText(
                frame,
                "ATTENDANCE SUCCESSFUL",
                (40, 190),
                cv2.FONT_HERSHEY_DUPLEX,
                1,
                (0, 255, 0),
                2
            )

            # MARK ATTENDANCE

            markAttendance(name)

            cv2.imshow(
                "Face Attendance System",
                frame
            )

            cv2.waitKey(10000)

            cap.release()

            cv2.destroyAllWindows()

            exit()

    # SHOW WINDOW

    cv2.imshow(
        "Face Attendance System",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()

cv2.destroyAllWindows()