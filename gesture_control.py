import ctypes
import math
import time
from collections import deque
from ctypes import POINTER, cast

import cv2
import mediapipe as mp
import pyautogui

try:
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    PYCAW_OK = True
except Exception:
    PYCAW_OK = False

CAMERA_INDEX = 0

TRACK_LANDMARK = 5
GAIN = 2.0
ACCEL = 1.0
ACCEL_REF = 0.03
DELTA_SMOOTHING = 0.5
JITTER_DEADZONE = 0.002

FIST_FRAMES = 6
LEFT_CLICK_COOLDOWN = 0.25
DRAG_HOLD_TIME = 0.30
DRAG_LOST_GRACE = 4

SCROLL_SPEED = 4000
SCROLL_DEADZONE = 0.004

VOL_GAIN = 2.0
VOL_DEADZONE = 0.003

ENABLE_SWIPE = True
SWIPE_WINDOW = 0.80
SWIPE_DIST = 0.15
SWIPE_HORIZ_RATIO = 1.5
SWIPE_COOLDOWN = 1.0
SWIPE_LEFT_IS_NEXT = True
SWIPE_NEEDS_STABLE = 3
SWIPE_GRACE = 0.30

THUMB_CLOSED_MAX = 0.85
THUMB_OPEN_MIN = 1.10

STABLE_FRAMES = 3

DISCRETE = {
    "RIGHT_CLICK": (8, 1.0, "Klik Kanan", lambda: pyautogui.rightClick()),
    "PLAYPAUSE": (8, 1.5, "Play/Pause", lambda: pyautogui.press("playpause")),
}

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()
ASPECT = 4 / 3

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20
PALM_IDS = (0, 5, 9, 13, 17)

POSE_LABELS = {
    "POINTER": "Kursor",
    "FIST": "Klik Kiri",
    "RIGHT_CLICK": "Klik Kanan",
    "SCROLL": "Scroll",
    "VOLUME": "Volume",
    "PLAYPAUSE": "Play/Pause",
    "NEUTRAL": "Netral",
    "NONE": "-",
}

HELP_LINES = [
    "Telunjuk: Kursor",
    "Kepalan: Klik Kiri (tahan = drag)",
    "3 jari: Klik Kanan",
    "2 jari (V): Scroll",
    "Telunjuk+kelingking: Volume",
    "Jempol saja: Play/Pause",
    "Telapak digeser: Geser Slide",
    "Telapak diam: Netral",
]


def dist(a, b):
    return math.hypot((a.x - b.x) * ASPECT, a.y - b.y)


def palm_center(lm):
    return (sum(lm[i].x for i in PALM_IDS) / len(PALM_IDS),
            sum(lm[i].y for i in PALM_IDS) / len(PALM_IDS))


def swipe_direction(hist):
    """Menilai riwayat gerakan telapak [(waktu, x, y), ...].
    Mengembalikan (arah, dx): arah = -1 (ke kiri), +1 (ke kanan), 0 (bukan swipe)."""
    if len(hist) < 3:
        return 0, 0.0
    _, x0, y0 = hist[0]
    _, x1, y1 = hist[-1]
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) >= SWIPE_DIST and abs(dx) > SWIPE_HORIZ_RATIO * abs(dy):
        return (1 if dx > 0 else -1), dx
    return 0, dx


def finger_states(lm):
    """Status 4 jari (True = terangkat) dan rasio jempol."""
    palm = max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)
    thumb_ratio = dist(lm[THUMB_TIP], lm[PINKY_MCP]) / palm
    states = {
        "i": lm[INDEX_TIP].y < lm[INDEX_PIP].y,
        "m": lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y,
        "r": lm[RING_TIP].y < lm[RING_PIP].y,
        "p": lm[PINKY_TIP].y < lm[PINKY_PIP].y,
    }
    return states, thumb_ratio


def classify(f, thumb_ratio):
    """Memetakan status jari menjadi nama pose. Jempol hanya dipakai untuk pose tanpa jari lain."""
    i, m, r, p = f["i"], f["m"], f["r"], f["p"]

    if i and m and r and p:
        return "NEUTRAL"                     # telapak terbuka
    if i and m and r:
        return "RIGHT_CLICK"                 # 3 jari
    if i and m and not (r or p):
        return "SCROLL"                      # 2 jari (V)
    if i and p and not (m or r):
        return "VOLUME"                      # tanduk: telunjuk + kelingking
    if i and not (m or r or p):
        return "POINTER"                     # telunjuk saja
    if not (i or m or r or p):
        if thumb_ratio >= THUMB_OPEN_MIN:
            return "PLAYPAUSE"               # jempol terbuka
        if thumb_ratio <= THUMB_CLOSED_MAX:
            return "FIST"                    # jempol menutup
        return "NONE"                        # ragu-ragu
    return "NONE"

def init_volume_control():
    """Mengembalikan objek volume, atau None jika pycaw tidak tersedia."""
    if not PYCAW_OK:
        print("[!] pycaw tidak tersedia: kontrol volume dinonaktifkan.")
        return None
    try:
        speakers = AudioUtilities.GetSpeakers()
        try:
            return speakers.EndpointVolume
        except AttributeError:
            interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
    except Exception as e:
        print(f"[!] Gagal menginisialisasi volume ({e}): kontrol volume dinonaktifkan.")
        return None


def force_release_left_button():
    """Melepas tombol kiri lewat WinAPI (tanpa pemeriksaan failsafe PyAutoGUI)."""
    try:
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
    except Exception:
        pass

def main():
    global ASPECT
    volume = init_volume_control()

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
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    enabled = True
    show_help = True
    last_pose = "NONE"
    pose_count = 0

    cur_x, cur_y = pyautogui.position()
    cursor_active = False
    prev_track = None
    sdx = sdy = 0.0

    mouse_down = False
    fist_start = 0.0
    lost_frames = 0
    last_left_press = 0.0

    prev_scroll_y = None
    prev_vol_y = None
    vol_level = 0.5

    swipe_hist = deque()
    last_swipe = 0.0
    last_neutral_time = 0.0
    swipe_dx = 0.0

    last_action = {name: 0.0 for name in DISCRETE}

    status_text = ""
    status_until = 0.0

    def set_status(msg, now, duration=1.0):
        nonlocal status_text, status_until
        status_text = msg
        status_until = now + duration

    def release_mouse():
        nonlocal mouse_down
        if mouse_down:
            pyautogui.mouseUp()
            mouse_down = False

    print("Berjalan. 'q' = keluar, 'p' = jeda/lanjutkan, 'h' = bantuan.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        ASPECT = w / h
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        now = time.time()

        lm = None
        pose = "NONE"
        thumb_ratio = 0.0
        fs = None
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            lm = hand.landmark
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            fs, thumb_ratio = finger_states(lm)
            pose = classify(fs, thumb_ratio)

        pose_count = pose_count + 1 if pose == last_pose else 1
        last_pose = pose
        stable = pose_count >= STABLE_FRAMES

        if enabled:
            if pose == "FIST":
                lost_frames = 0
                if (not mouse_down and pose_count >= FIST_FRAMES
                        and now - last_left_press >= LEFT_CLICK_COOLDOWN):
                    pyautogui.mouseDown()
                    mouse_down = True
                    fist_start = now
                    last_left_press = now
                    set_status("Klik Kiri", now)
            elif mouse_down:
                lost_frames += 1
                if lost_frames >= DRAG_LOST_GRACE:
                    release_mouse()

            drag_ready = mouse_down and pose == "FIST" and (now - fist_start >= DRAG_HOLD_TIME)
            want_move = (pose == "POINTER" and stable and not mouse_down) or drag_ready

            if want_move and lm is not None:
                if not cursor_active:
                    cur_x, cur_y = pyautogui.position()
                    prev_track = None
                    sdx = sdy = 0.0
                    cursor_active = True

                tx, ty = lm[TRACK_LANDMARK].x, lm[TRACK_LANDMARK].y
                if prev_track is not None:
                    ddx = tx - prev_track[0]
                    ddy = ty - prev_track[1]
                    speed = math.hypot(ddx, ddy)
                    if speed < JITTER_DEADZONE:
                        ddx = ddy = 0.0
                    else:
                        gain = GAIN * (1 + ACCEL * min(speed / ACCEL_REF, 1.0))
                        ddx *= gain * SCREEN_W
                        ddy *= gain * SCREEN_H
                    sdx += (ddx - sdx) * DELTA_SMOOTHING
                    sdy += (ddy - sdy) * DELTA_SMOOTHING
                    cur_x = min(max(cur_x + sdx, 2), SCREEN_W - 3)
                    cur_y = min(max(cur_y + sdy, 2), SCREEN_H - 3)
                    pyautogui.moveTo(int(cur_x), int(cur_y))
                prev_track = (tx, ty)
                set_status("Drag" if mouse_down else "Kursor", now, 0.3)
            else:
                cursor_active = False

            if pose == "SCROLL" and stable and lm is not None:
                y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) / 2
                if prev_scroll_y is not None:
                    dy = prev_scroll_y - y
                    if abs(dy) > SCROLL_DEADZONE:
                        pyautogui.scroll(int(dy * SCROLL_SPEED))
                        set_status("Scroll", now, 0.3)
                prev_scroll_y = y
            else:
                prev_scroll_y = None

            if pose == "VOLUME" and stable and lm is not None:
                if volume is None:
                    set_status("Volume tidak tersedia", now, 0.5)
                else:
                    cy = palm_center(lm)[1]
                    if prev_vol_y is None:
                        try:
                            vol_level = volume.GetMasterVolumeLevelScalar()
                        except Exception:
                            vol_level = 0.5
                    else:
                        dy = prev_vol_y - cy
                        if abs(dy) > VOL_DEADZONE:
                            vol_level = min(max(vol_level + dy * VOL_GAIN, 0.0), 1.0)
                            volume.SetMasterVolumeLevelScalar(vol_level, None)
                    prev_vol_y = cy
                    set_status(f"Volume: {int(vol_level * 100)}%", now, 0.3)
            else:
                prev_vol_y = None

            if ENABLE_SWIPE:
                if pose == "NEUTRAL" and pose_count >= SWIPE_NEEDS_STABLE and lm is not None:
                    last_neutral_time = now
                    cx, cy = palm_center(lm)
                    swipe_hist.append((now, cx, cy))
                elif now - last_neutral_time > SWIPE_GRACE:
                    swipe_hist.clear()

                while swipe_hist and now - swipe_hist[0][0] > SWIPE_WINDOW:
                    swipe_hist.popleft()

                direction, swipe_dx = swipe_direction(swipe_hist)
                if direction != 0 and now - last_swipe >= SWIPE_COOLDOWN:
                    moved_left = direction < 0
                    go_next = moved_left if SWIPE_LEFT_IS_NEXT else not moved_left
                    pyautogui.press("right" if go_next else "left")
                    set_status("Geser Slide", now)
                    last_swipe = now
                    swipe_hist.clear()
                    swipe_dx = 0.0
            else:
                swipe_hist.clear()
                swipe_dx = 0.0

            if pose in DISCRETE:
                frames_needed, cooldown, label, action = DISCRETE[pose]
                if pose_count == frames_needed and now - last_action[pose] >= cooldown:
                    action()
                    last_action[pose] = now
                    set_status(label, now)
        else:
            release_mouse()
            cursor_active = False
            prev_scroll_y = None
            prev_vol_y = None
            swipe_hist.clear()

        state = "AKTIF" if enabled else "JEDA (tekan p)"
        color = (0, 255, 0) if enabled else (0, 0, 255)
        cv2.putText(frame, f"Kontrol: {state}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, f"Gestur: {POSE_LABELS.get(pose, pose)}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        if now < status_until:
            cv2.putText(frame, status_text, (10, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        if fs is not None:
            flags = " ".join(f"{k.upper()}{int(v)}" for k, v in fs.items())
            extra = f"  geser={swipe_dx:+.2f}/{SWIPE_DIST:.2f}" if pose == "NEUTRAL" else ""
            cv2.putText(frame, f"{flags}  T={thumb_ratio:.2f}{extra}", (10, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        if show_help:
            y0 = h - 10 - 18 * len(HELP_LINES)
            for n, line in enumerate(HELP_LINES):
                cv2.putText(frame, line, (10, y0 + 18 * n + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        cv2.imshow("Kontrol Gestur (q = keluar, p = jeda, h = bantuan)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            enabled = not enabled
        if key == ord("h"):
            show_help = not show_help

    release_mouse()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        force_release_left_button()