import math
import time

import cv2
import mediapipe as mp
import pyautogui

# ---------------------------------------------------------------- Konfigurasi
CAMERA_INDEX = 0

# Mode gerak RELATIF (seperti touchpad): kursor bergerak sesuai ARAH dan JARAK geseran
# telunjuk, bukan mengikuti posisinya. Jika telunjuk sudah mentok di tepi kamera,
# turunkan tangan (ubah gestur), kembalikan ke tengah, lalu geser lagi, sama seperti
# mengangkat jari dari touchpad.
#
# SENSITIVITAS: geseran telunjuk selebar seluruh frame kamera = GAIN x lebar layar.
# Contoh GAIN = 2.0 -> geser setengah lebar frame, kursor menyeberangi satu layar penuh.
GAIN = 2.0
ACCEL = 1.0               # percepatan: gerakan cepat diperkuat hingga (1 + ACCEL) kali
ACCEL_REF = 0.03          # kecepatan (per frame, skala 0-1) di mana percepatan penuh tercapai
DELTA_SMOOTHING = 0.5     # 0-1, makin kecil makin halus tapi makin lambat
JITTER_DEADZONE = 0.002   # getaran telunjuk di bawah ini (skala 0-1) diabaikan

STABLE_FRAMES = 3         # gestur harus stabil sekian frame sebelum dipakai
RIGHT_CLICK_FRAMES = 8    # gestur klik kanan harus ditahan sekian frame
RIGHT_CLICK_COOLDOWN = 1.0  # detik

PINCH_CLOSE = 0.28        # rasio jarak (ibu jari-telunjuk)/ukuran telapak -> dianggap cubit
PINCH_OPEN = 0.40         # rasio di atas ini -> cubit dianggap lepas (hysteresis)
LEFT_CLICK_COOLDOWN = 0.25  # jeda minimum antar-cubitan (detik); cubit 2x cepat = double click

# Tahan cubitan = tahan klik kiri, lalu geser telunjuk = drag (misalnya memblok teks).
# Di awal cubitan kursor dibekukan sebentar agar klik cepat tidak ikut bergeser.
DRAG_HOLD_TIME = 0.30     # detik cubitan ditahan sebelum kursor boleh digeser
# Jika gestur/tangan sempat tidak terdeteksi saat drag, tombol baru dilepas setelah
# sekian frame berturut-turut (mencegah drag putus karena deteksi berkedip).
DRAG_LOST_GRACE = 6

SCROLL_SPEED = 4000       # makin besar makin cepat
SCROLL_DEADZONE = 0.004   # gerakan vertikal kecil di bawah ini diabaikan

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()

# ---------------------------------------------------------------- Analisis tangan
WRIST = 0
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20
THUMB_TIP = 4


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def classify(lm):
    """Klasifikasi pose berdasarkan 4 jari (ibu jari diabaikan agar bisa dipakai mencubit)."""
    index = lm[INDEX_TIP].y < lm[INDEX_PIP].y
    middle = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring = lm[RING_TIP].y < lm[RING_PIP].y
    pinky = lm[PINKY_TIP].y < lm[PINKY_PIP].y

    if index and middle and ring and not pinky:
        return "RIGHT_CLICK"
    if index and middle and not (ring or pinky):
        return "SCROLL"
    if index and not (middle or ring or pinky):
        return "POINTER"
    return "NONE"


# ---------------------------------------------------------------- Program utama
def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Kamera tidak dapat dibuka. Coba ubah CAMERA_INDEX.")
        return

    # Resolusi lebih kecil = pemrosesan lebih cepat = kursor lebih responsif
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    enabled = True
    last_pose = "NONE"
    pose_count = 0

    cur_x, cur_y = pyautogui.position()
    pointer_active = False
    pinched = False
    prev_tip = None           # posisi telunjuk pada frame sebelumnya
    sdx = sdy = 0.0           # perpindahan kursor yang sudah dihaluskan
    prev_scroll_y = None
    last_left_click = 0.0
    last_right_click = 0.0
    status_text = ""

    mouse_down = False        # True selama tombol kiri sedang ditahan
    pinch_start = 0.0         # waktu cubitan dimulai
    lost_frames = 0           # frame berturut-turut gestur hilang saat drag

    def release_mouse():
        nonlocal mouse_down
        if mouse_down:
            pyautogui.mouseUp()
            mouse_down = False

    print("Berjalan. 'q' = keluar, 'p' = jeda/lanjutkan.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        now = time.time()

        pose = "NONE"
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            lm = hand.landmark
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            pose = classify(lm)

            pose_count = pose_count + 1 if pose == last_pose else 1
            last_pose = pose

            if enabled:
                stable = pose_count >= STABLE_FRAMES

                # ---------------- Gerak kursor, klik kiri, dan tahan-geser (drag)
                if pose == "POINTER" and stable:
                    lost_frames = 0
                    if not pointer_active:
                        cur_x, cur_y = pyautogui.position()  # mulai dari posisi kursor saat ini
                        prev_tip = None
                        sdx = sdy = 0.0
                        pointer_active = True

                    palm_size = dist(lm[WRIST], lm[MIDDLE_MCP])
                    ratio = dist(lm[THUMB_TIP], lm[INDEX_TIP]) / max(palm_size, 1e-6)

                    # Hysteresis cubitan: cubit = tombol kiri DITEKAN, lepas = DILEPAS
                    if not pinched and ratio < PINCH_CLOSE:
                        pinched = True
                        pinch_start = now
                        prev_tip = None
                        sdx = sdy = 0.0
                        if now - last_left_click >= LEFT_CLICK_COOLDOWN:
                            pyautogui.mouseDown()
                            mouse_down = True
                            last_left_click = now
                            status_text = "Klik kiri (tahan untuk drag)"
                    elif pinched and ratio > PINCH_OPEN:
                        pinched = False
                        release_mouse()
                        prev_tip = None
                        sdx = sdy = 0.0

                    # Kursor dibekukan sebentar di awal cubitan agar klik cepat tidak meleset.
                    # Jika cubitan ditahan lebih lama dari DRAG_HOLD_TIME, kursor boleh digeser (drag).
                    drag_ready = (not pinched) or (now - pinch_start >= DRAG_HOLD_TIME)
                    if drag_ready:
                        tip_x, tip_y = lm[INDEX_TIP].x, lm[INDEX_TIP].y
                        if prev_tip is not None:
                            ddx = tip_x - prev_tip[0]
                            ddy = tip_y - prev_tip[1]
                            speed = math.hypot(ddx, ddy)
                            if speed < JITTER_DEADZONE:
                                ddx = ddy = 0.0
                            else:
                                # Percepatan: gerakan cepat diperkuat, gerakan lambat tetap presisi
                                gain = GAIN * (1 + ACCEL * min(speed / ACCEL_REF, 1.0))
                                ddx *= gain * SCREEN_W
                                ddy *= gain * SCREEN_H
                            sdx += (ddx - sdx) * DELTA_SMOOTHING
                            sdy += (ddy - sdy) * DELTA_SMOOTHING
                            # Batasi di dalam layar; hindari titik (0,0) yang memicu failsafe
                            cur_x = min(max(cur_x + sdx, 2), SCREEN_W - 3)
                            cur_y = min(max(cur_y + sdy, 2), SCREEN_H - 3)
                            pyautogui.moveTo(int(cur_x), int(cur_y))
                            status_text = "Drag" if mouse_down else "Gerak kursor"
                        prev_tip = (tip_x, tip_y)
                    else:
                        # Awal cubitan: kursor diam dan referensi direset agar tidak meloncat
                        prev_tip = None
                        sdx = sdy = 0.0
                elif mouse_down:
                    # Gestur sempat hilang saat drag: tunggu beberapa frame sebelum melepas tombol
                    lost_frames += 1
                    if lost_frames >= DRAG_LOST_GRACE:
                        release_mouse()
                        pointer_active = False
                        pinched = False
                        prev_tip = None
                        sdx = sdy = 0.0
                else:
                    pointer_active = False
                    pinched = False

                # ---------------- Scroll
                if pose == "SCROLL" and stable:
                    y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) / 2
                    if prev_scroll_y is not None:
                        dy = prev_scroll_y - y  # positif jika tangan bergerak naik
                        if abs(dy) > SCROLL_DEADZONE:
                            pyautogui.scroll(int(dy * SCROLL_SPEED))
                            status_text = "Scroll " + ("naik" if dy > 0 else "turun")
                    prev_scroll_y = y
                else:
                    prev_scroll_y = None

                # ---------------- Klik kanan
                if pose == "RIGHT_CLICK" and pose_count >= RIGHT_CLICK_FRAMES:
                    if now - last_right_click >= RIGHT_CLICK_COOLDOWN:
                        pyautogui.rightClick()
                        last_right_click = now
                        status_text = "Klik kanan"
        else:
            last_pose = "NONE"
            pose_count = 0
            prev_scroll_y = None
            if mouse_down:
                lost_frames += 1
                if lost_frames >= DRAG_LOST_GRACE:
                    release_mouse()
                    pointer_active = False
                    pinched = False
                    prev_tip = None
                    sdx = sdy = 0.0
            else:
                pointer_active = False
                pinched = False

        # Tampilan informasi
        state = "AKTIF" if enabled else "JEDA (tekan p)"
        color = (0, 255, 0) if enabled else (0, 0, 255)
        cv2.putText(frame, f"Kontrol: {state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Pose: {pose}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, status_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Virtual Mouse (q = keluar, p = jeda)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            enabled = not enabled
            release_mouse()
            pointer_active = False
            pinched = False
            prev_tip = None
            prev_scroll_y = None

    release_mouse()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


def force_release_left_button():
    """Melepas tombol kiri lewat WinAPI (tanpa pemeriksaan failsafe PyAutoGUI)."""
    try:
        import ctypes
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    finally:
        # Jaga-jaga: jika program berhenti mendadak (error / failsafe) saat tombol sedang
        # ditahan, tombol kiri tetap dilepas agar mouse tidak "tersangkut".
        force_release_left_button()