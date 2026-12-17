import socket
import serial
import cv2
import numpy as np
import threading
import time
import torch

from ultralytics import YOLO  # оставляем для совместимости, но не используем для загрузки


# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================
HOST = '0.0.0.0'
PORT = 5000
ARDUINO_PORT = '/dev/ttyACM0'
BAUD = 9600

MODEL_PATH = 'best.pt'          # ваш обученный YOLOv5 best.pt
INFER_EVERY = 10                # инференс раз в N кадров
DROP_BEFORE_READ = 1            # сброс буфера камеры перед чтением
JPEG_QUALITY = 70
CONF_THRESHOLD = 0.1
IMGSZ = 320                     # размер входа для YOLOv5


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
cap = cv2.VideoCapture('/dev/cam2dof', cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Не удалось открыть камеру")
    exit(1)


# ============================================================
# YOLOv5 — ЗАГРУЗКА ЧЕРЕЗ torch.hub
# ============================================================
try:
    print(f"Загрузка YOLOv5 модели: {MODEL_PATH}")
    model = torch.hub.load('/root/computer_vision_diplom/OrangePI/yolov5', 'custom', path=MODEL_PATH, source='local')
    model.conf = CONF_THRESHOLD   # порог уверенности задаётся у модели
    model.iou = 0.45
    model.classes = None          # все классы
    model.max_det = 100
    print(f"Модель YOLOv5 загружена: {MODEL_PATH}")
    print(f"Классы: {model.names}")
except Exception as e:
    print(f"Ошибка загрузки модели YOLOv5: {e}")
    exit(1)

last_names = model.names


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def send_to_arduino(cmd):
    try:
        ser.write((cmd + '\n').encode())
        print(f"-> Arduino: {cmd}")
    except Exception as e:
        print(f"Ошибка отправки: {e}")


def draw_cached(frame, boxes, names):
    """Рисует сохранённые рамки на кадре."""
    for (x1, y1, x2, y2, cls_id, conf) in boxes:
        label = f"{names[cls_id]}: {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


# ============================================================
# ОБРАБОТКА КОМАНД ОТ КОМПЬЮТЕРА
# ============================================================
def handle_client(client_socket):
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
# ОТПРАВКА ВИДЕО С ИНФЕРЕНСОМ YOLOv5
# ============================================================
def stream_video(client_socket):
    frame_counter = 0
    infer_count = 0
    sent_count = 0
    last_boxes = []

    try:
        while True:
            for _ in range(DROP_BEFORE_READ):
                cap.grab()

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            frame_counter += 1

            # --- инференс YOLOv5 раз в INFER_EVERY кадров ---
            if frame_counter % INFER_EVERY == 0 or not last_boxes:
                try:
                    t0 = time.time()
                    results = model(frame, size=IMGSZ)   # YOLOv5: size=, а не imgsz=
                    dt = time.time() - t0
                    infer_count += 1

                    # YOLOv5: results.xyxy[0] — тензор (N, 6): x1,y1,x2,y2,conf,cls
                    last_boxes = []
                    for det in results.xyxy[0]:
                        x1, y1, x2, y2 = map(int, det[:4].tolist())
                        conf = float(det[4].item())
                        cls_id = int(det[5].item())
                        last_boxes.append((x1, y1, x2, y2, cls_id, conf))

                    print(f"[infer {infer_count}] {dt:.2f}s, detections: {len(last_boxes)}")
                except Exception as e:
                    print(f"Ошибка инференса: {e}")

            # --- отрисовка кэшированных рамок на свежем кадре ---
            try:
                out_frame = draw_cached(frame.copy(), last_boxes, last_names)
            except Exception as e:
                print(f"Ошибка отрисовки: {e}")
                out_frame = frame

            # --- кодирование ---
            ok, buffer = cv2.imencode(
                '.jpg', out_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            if not ok:
                print("imencode failed")
                continue

            # --- отправка с защитой от разрыва ---
            data = buffer.tobytes()
            try:
                client_socket.sendall(len(data).to_bytes(4, 'big'))
                client_socket.sendall(data)
            except (BrokenPipeError, ConnectionResetError) as e:
                print(f"Клиент отключился: {e}")
                break
            except OSError as e:
                print(f"Ошибка сокета: {e}")
                break

            sent_count += 1
            if sent_count % 60 == 0:
                print(f"sent: {sent_count} frames")

    except Exception as e:
        print(f"Ошибка видео: {e}")
    finally:
        try:
            client_socket.close()
            print("Сокет клиента закрыт.")
        except Exception:
            pass


# ============================================================
# СЕРВЕР — принимает новые подключения в цикле
# ============================================================
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)
print(f"Сервер запущен на {HOST}:{PORT}. Ожидание подключения...")

try:
    while True:
        client_sock, addr = server.accept()
        print(f"Подключен клиент: {addr}")
        threading.Thread(target=handle_client, args=(client_sock,), daemon=True).start()
        stream_video(client_sock)
        print("Клиент отключён, ждём следующего...")
except KeyboardInterrupt:
    print("\nСервер остановлен.")
finally:
    server.close()
    cap.release()