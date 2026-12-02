import socket
import serial
import cv2
import numpy as np
import threading
import time

from ultralytics import YOLO


# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================
HOST = '0.0.0.0'
PORT = 5000
ARDUINO_PORT = '/dev/ttyACM0'
BAUD = 9600

MODEL_PATH = 'best.pt'          # положите best.pt рядом со скриптом
INFER_EVERY = 10                # инференс раз в N кадров (Вариант А)
DROP_BEFORE_READ = 3            # сколько кадров сбрасывать перед чтением (свежесть)
JPEG_QUALITY = 70

# Размер, к которому паддим кадр перед инференсом.
# Модель обучена на 640x640 — сохраняем квадрат, чтобы не искажать пропорции.
MODEL_INPUT = 640


# ============================================================
# ARDUINO
# ============================================================
try:
    ser = serial.Serial(ARDUINO_PORT, BAUD, timeout=1)
    time.sleep(2)
    print(f"Arduino подключен к {ARDUINO_PORT}")
except Exception as e:
    print(f"Ошибка подключения к Arduino: {e}")
    exit(1)


# ============================================================
# КАМЕРА
# ============================================================
cap = cv2.VideoCapture('/dev/video1', cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Не удалось открыть камеру")
    exit(1)


# ============================================================
# YOLO
# ============================================================
try:
    model = YOLO(MODEL_PATH)
    print(f"Модель YOLO загружена: {MODEL_PATH}")
    print(f"Классы: {model.names}")
except Exception as e:
    print(f"Ошибка загрузки модели YOLO: {e}")
    exit(1)


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def pad_to_square(frame, target=MODEL_INPUT):
    """
    Вписывает кадр в квадрат target×target с сохранением пропорций
    (чёрные поля сверху/снизу или слева/справа).
    Возвращает (square, y_off, x_off, h, w) — чтобы потом обрезать обратно.
    """
    h, w = frame.shape[:2]

    # масштаб, чтобы кадр влез в target×target с сохранением пропорций
    scale = min(target / w, target / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    square = np.zeros((target, target, 3), dtype=np.uint8)
    y_off = (target - new_h) // 2
    x_off = (target - new_w) // 2
    square[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    return square, y_off, x_off, new_h, new_w


def unpad(annotated_square, y_off, x_off, h, w, orig_h, orig_w):
    """
    Вырезает размеченную область из квадрата и возвращает её
    к исходному размеру кадра (orig_h × orig_w).
    """
    cropped = annotated_square[y_off:y_off + h, x_off:x_off + w]
    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def send_to_arduino(cmd):
    try:
        ser.write((cmd + '\n').encode())
        print(f"-> Arduino: {cmd}")
    except Exception as e:
        print(f"Ошибка отправки: {e}")


# ============================================================
# ОБРАБОТКА КОМАНД ОТ КОМПЬЮТЕРА
# ============================================================
def handle_client(client_socket):
    """Принимает команды от компьютера. Сокет НЕ закрывает — это делает stream_video."""
    while True:
        try:
            data = client_socket.recv(1024).decode().strip()
            if not data:
                break
            print(f"<- Компьютер: {data}")

            if data == 'W':
                send_to_arduino("M,200,0")
            elif data == 'S':
                send_to_arduino("M,200,1")
            elif data == 'A':
                send_to_arduino("S,135")
            elif data == 'D':
                send_to_arduino("S,45")
            elif data == 'Q':
                send_to_arduino("T,200,1")
            elif data == 'E':
                send_to_arduino("T,200,0")
            elif data == 'Z':
                send_to_arduino("M,0,1")
            elif data == 'C':
                send_to_arduino("S,90")
            elif data.startswith('CAM,'):
                try:
                    parts = data.split(',')
                    pan = int(parts[1])
                    tilt = int(parts[2])
                    pan = max(0, min(180, pan))
                    tilt = max(0, min(180, tilt))
                    send_to_arduino(f"C,{pan},{tilt}")
                except (ValueError, IndexError):
                    print(f"Некорректная команда камеры: {data}")
            elif data == 'STOP':
                send_to_arduino("M,0,1")
        except Exception as e:
            print(f"Ошибка клиента: {e}")
            break
    print("Поток команд завершён.")


# ============================================================
# ОТПРАВКА ВИДЕО С ИНФЕРЕНСОМ (Вариант А + паддинг)
# ============================================================
def stream_video(client_socket):
    """
    Отправляет видео. Инференс выполняется раз в INFER_EVERY кадров,
    между инференсами отправляется последний размеченный кадр.
    Перед каждым чтением буфер камеры сбрасывается (DROP_BEFORE_READ),
    чтобы не копить устаревшие кадры и не создавать задержку.
    Именно этот поток закрывает сокет в finally.
    """
    frame_counter = 0
    last_out = None

    try:
        while True:
            # --- сброс буфера камеры: читаем всегда свежий кадр ---
            for _ in range(DROP_BEFORE_READ):
                cap.grab()

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_counter += 1

            # --- инференс раз в INFER_EVERY кадров ---
            if frame_counter % INFER_EVERY == 0 or last_out is None:
                orig_h, orig_w = frame.shape[:2]

                square, y_off, x_off, new_h, new_w = pad_to_square(frame)

                try:
                    results = model(square, verbose=False)
                    annotated_square = results[0].plot()
                    last_out = unpad(
                        annotated_square,
                        y_off, x_off, new_h, new_w,
                        orig_h, orig_w
                    )
                except Exception as e:
                    print(f"Ошибка инференса: {e}")
                    last_out = frame
            else:
                # между инференсами показываем последний размеченный кадр
                last_out = last_out

            # --- кодирование и отправка ---
            _, buffer = cv2.imencode(
                '.jpg', last_out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            data = buffer.tobytes()
            client_socket.sendall(len(data).to_bytes(4, 'big'))
            client_socket.sendall(data)

    except (BrokenPipeError, ConnectionResetError, OSError) as e:
        print(f"Соединение потеряно: {e}")
    except Exception as e:
        print(f"Ошибка видео: {e}")
    finally:
        try:
            client_socket.close()
            print("Сокет закрыт.")
        except Exception:
            pass


# ============================================================
# СЕРВЕР
# ============================================================
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)
print(f"Сервер запущен на {HOST}:{PORT}. Ожидание подключения...")

client_sock, addr = server.accept()
print(f"Подключен клиент: {addr}")

threading.Thread(target=handle_client, args=(client_sock,), daemon=True).start()
stream_video(client_sock)