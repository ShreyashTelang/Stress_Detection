from pynput import mouse
import time

movements = []
last_position = None
last_time = None

def on_move(x, y):
    global last_position, last_time
    current_time = time.time()
    if last_position is not None:
        dx = x - last_position[0]
        dy = y - last_position[1]
        distance = (dx**2 + dy**2)**0.5
        dt = current_time - last_time
        speed = distance / max(dt, 0.001)
        movements.append(speed)
    last_position = (x, y)
    last_time = current_time

def get_mouse_features():
    if len(movements) == 0:
        return 0 
    avg_speed = sum(movements) / len(movements)
    return avg_speed

listener = mouse.Listener(on_move=on_move)
listener.start()