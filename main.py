import argparse
import os

import cv2
from ultralytics import YOLO

import config
from counter import LineCounter
from utils import CSVLogger, FPSMeter, draw_box, draw_line, draw_panel, ensure_dirs

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def run_image(model, path):
    """Image mode: only the total people count (no line-crossing)."""
    results = model(path, classes=[0], conf=config.CONF, verbose=False)
    frame = results[0].plot()
    total = len(results[0].boxes)
    cv2.putText(frame, f"People: {total}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(config.OUTPUT_IMAGE, frame)
    print(f"\nPeople count: {total}  (saved: {config.OUTPUT_IMAGE})")
    cv2.imshow("People Counter", frame)
    print("Press any key to close the window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(model, source):
    """Video / webcam mode: IN/OUT counting with a virtual line."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open the source: {source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30

    line_y = int(h * config.LINE_POSITION)
    counter = LineCounter(line_y, config.IN_DIRECTION)
    fps_meter = FPSMeter()
    logger = CSVLogger(config.LOG_FILE)

    writer = None
    if config.SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(config.OUTPUT_VIDEO, fourcc, fps_in, (w, h))

    print("\nRunning... press 'q' in the window to stop.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.track(frame, persist=True, classes=[0],
                              conf=config.CONF, verbose=False, tracker="bytetrack.yaml")
        boxes = results[0].boxes
        now = len(boxes)

        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.int().cpu().tolist()
            for tid, box in zip(ids, xyxy):
                cy = (box[1] + box[3]) // 2
                event = counter.update(tid, cy)
                if event:
                    logger.log(event, tid, counter.count_in, counter.count_out)
                draw_box(frame, box, tid)

        draw_line(frame, line_y)
        draw_panel(frame, counter.count_in, counter.count_out,
                   now, fps_meter.tick())

        if writer:
            writer.write(frame)
        cv2.imshow("People Counter", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    logger.close()
    cv2.destroyAllWindows()
    print(f"Final -> IN: {counter.count_in}, OUT: {counter.count_out}")


# ---------------- User input helpers ----------------
def ask_path(kind, extensions):
    """Ask the user for a file path. Type 'b' to go back to the menu."""
    while True:
        path = input(f"\nEnter the {kind} path (or 'b' to go back): ").strip()
        path = path.strip('"').strip("'")   # remove quotes added by drag-and-drop
        if path.lower() == "b":
            return None
        if not os.path.isfile(path):
            print("File not found. Please check the path and try again.")
            continue
        if not path.lower().endswith(extensions):
            print(f"Unsupported format. Allowed: {', '.join(extensions)}")
            continue
        return path


def ask_camera_index():
    val = input("Enter camera number (press Enter for 0): ").strip()
    return int(val) if val.isdigit() else 0


def menu(model):
    while True:
        print("\n===== People Counter =====")
        print("1 - Image")
        print("2 - Live Camera")
        print("3 - Video file")
        print("4 - Exit")
        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            path = ask_path("image", IMAGE_EXT)
            if path:
                run_image(model, path)
        elif choice == "2":
            run_video(model, ask_camera_index())
        elif choice == "3":
            path = ask_path("video", VIDEO_EXT)
            if path:
                run_video(model, path)
        elif choice == "4":
            print("Bye!")
            break
        else:
            print("Invalid option. Please choose a number from 1 to 4.")


def main():
    parser = argparse.ArgumentParser(description="People Counter (YOLOv8)")
    parser.add_argument("source", nargs="?", default=None,
                        help="Optional: 0 = webcam, or the path of an image/video")
    args = parser.parse_args()

    ensure_dirs(config.OUTPUT_DIR, "videos")
    model = YOLO(config.MODEL)

    # If a source is given on the command line, skip the menu
    if args.source is not None:
        src = args.source
        if src.isdigit():
            run_video(model, int(src))
        elif src.lower().endswith(IMAGE_EXT) and os.path.exists(src):
            run_image(model, src)
        elif os.path.exists(src):
            run_video(model, src)
        else:
            print(f"File not found: {src}")
        return

    menu(model)


if __name__ == "__main__":
    main()
