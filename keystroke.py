from pynput import keyboard
import time

keystroke_times = []
last_time = None
key_count = 0

def on_press(key):
    global last_time, key_count
    current_time = time.time()
    if last_time is not None:
        delay = current_time - last_time
        keystroke_times.append(delay) 
    last_time = current_time
    key_count += 1

def get_keystroke_features():
    if len(keystroke_times) == 0:
        return 0, 0
    avg_delay = sum(keystroke_times) / len(keystroke_times)
    typing_speed = key_count / max(1, sum(keystroke_times))
    return avg_delay, typing_speed

listener = keyboard.Listener(on_press=on_press)
listener.start()