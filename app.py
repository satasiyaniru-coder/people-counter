import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from counter import LineCounter
from utils import FPSMeter, draw_box, draw_line

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
SAMPLE_EVERY = 5      # one chart point every 5 frames
MAX_POINTS = 600      # max points shown in the charts

st.set_page_config(page_title="People Counter", layout="wide")
st.title("People Counter Dashboard")


# ---------------- Session state ----------------
def init_state(force=False):
    if force or "events" not in st.session_state:
        st.session_state.events = []
    if force or "summary" not in st.session_state or len(st.session_state.summary) != 5:
        st.session_state.summary = (0, 0, 0, 0.0, 0)   # in, out, now, fps, peak
    if force or "hist" not in st.session_state:
        st.session_state.hist = {"people": [], "ins": [], "outs": []}
    if force or "last" not in st.session_state:
        st.session_state.last = None
    if "tests" not in st.session_state:
        st.session_state.tests = []                     # accuracy test history


init_state()


@st.cache_resource
def load_model(name):
    return YOLO(name)


def clean_path(p):
    return p.strip().strip('"').strip("'")


def accuracy(manual, system):
    """Accuracy % = (1 - |system - manual| / manual) * 100"""
    if manual == 0:
        return 100.0 if system == 0 else 0.0
    return max(0.0, 1 - abs(system - manual) / manual) * 100


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
conf = st.sidebar.slider("Confidence", 0.1, 0.9, 0.4, 0.05)
line_pos = st.sidebar.slider("Line position", 0.1, 0.9, 0.5, 0.05)
in_dir = st.sidebar.radio("IN direction", ["down", "up"], horizontal=True)

st.sidebar.divider()
st.sidebar.header("Input")
source_type = st.sidebar.radio("Input source", ["Image", "Live Camera", "Video file"])

cam_index = 0
method = None
uploaded = None
path_text = ""

if source_type == "Live Camera":
    cam_index = st.sidebar.number_input("Camera number", 0, 5, 0)
else:
    method = st.sidebar.radio("File input method", ["Upload", "Enter path"], horizontal=True)
    if method == "Upload":
        types = ["jpg", "jpeg", "png", "bmp", "webp"] if source_type == "Image" \
            else ["mp4", "avi", "mov", "mkv"]
        uploaded = st.sidebar.file_uploader(f"Upload {source_type.lower()}", type=types)
    else:
        path_text = st.sidebar.text_input(
            f"Full path of the {source_type.lower()}",
            placeholder=r"C:\Users\Nirguna\Pictures\crowd.jpg",
        )

start = False
if source_type != "Image":
    b1, b2 = st.sidebar.columns(2)
    start = b1.button("▶ Start", width="stretch")
    b2.button("⏹ Stop", width="stretch")

st.sidebar.divider()
if st.sidebar.button("🔄 Reset dashboard", width="stretch"):
    init_state(force=True)       # clears counts, charts and log (accuracy history is kept)
    st.rerun()

# ---------------- Layout ----------------
c1, c2, c3, c4, c5 = st.columns(5)
m_in, m_out, m_now, m_peak, m_fps = (c1.empty(), c2.empty(), c3.empty(),
                                     c4.empty(), c5.empty())
frame_ph = st.empty()
chart_ph = st.empty()


def show_metrics(i, o, n, f, peak):
    m_in.metric("IN", i)
    m_out.metric("OUT", o)
    m_now.metric("Now in frame", n)
    m_peak.metric("Peak count", peak)
    m_fps.metric("FPS", f"{f:.1f}")


def render_charts(h):
    if not h["people"]:
        return
    with chart_ph.container():
        a, b, c = st.columns(3)
        a.subheader("People in frame")
        a.line_chart(pd.DataFrame({"People": h["people"]}))
        b.subheader("IN / OUT over time")
        b.line_chart(pd.DataFrame({"IN": h["ins"], "OUT": h["outs"]}))
        c.subheader("IN vs OUT")
        c.bar_chart(pd.DataFrame({"Count": [h["ins"][-1], h["outs"][-1]]},
                                 index=["IN", "OUT"]))


show_metrics(*st.session_state.summary)
render_charts(st.session_state.hist)
model = load_model(model_name)

# ---------------- Image mode ----------------
if source_type == "Image":
    data = None
    src_name = ""
    if method == "Upload" and uploaded:
        data = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        src_name = uploaded.name
    elif method == "Enter path" and path_text.strip():
        p = clean_path(path_text)
        if not os.path.isfile(p):
            st.error("File not found. Please check the path.")
        elif not p.lower().endswith(IMAGE_EXT):
            st.error(f"Unsupported format. Allowed: {', '.join(IMAGE_EXT)}")
        else:
            data = cv2.imread(p)
            src_name = os.path.basename(p)

    if data is not None:
        res = model(data, classes=[0], conf=conf, verbose=False)
        total = len(res[0].boxes)
        annotated = data.copy()
        fs = max(0.5, annotated.shape[1] / 1000)
        th = max(1, int(annotated.shape[1] / 600))
        for n, (x1, y1, x2, y2) in enumerate(res[0].boxes.xyxy.int().cpu().tolist(), start=1):
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), th)
            cv2.putText(annotated, f"Person {n}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 200, 0), th)
        frame_ph.image(annotated, channels="BGR", width="stretch")
        frame_ph.image(res[0].plot(), channels="BGR", width="stretch")
        show_metrics(0, 0, total, 0.0, total)
        st.success(f"People detected: {total}")
        st.session_state.last = {"type": "image", "total": total,
                                 "in": 0, "out": 0, "source": src_name}
    else:
        st.info("Upload an image or enter its path to get started.")

# ---------------- Video / Camera mode ----------------
elif start:
    source = None
    src_name = "webcam"

    if source_type == "Live Camera":
        source = int(cam_index)
    elif method == "Upload":
        if not uploaded:
            st.warning("Please upload a video first.")
            st.stop()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded.read())
        tmp.close()
        source = tmp.name
        src_name = uploaded.name
    else:
        p = clean_path(path_text)
        if not p:
            st.warning("Please enter the video path.")
            st.stop()
        if not os.path.isfile(p):
            st.error("File not found. Please check the path.")
            st.stop()
        if not p.lower().endswith(VIDEO_EXT):
            st.error(f"Unsupported format. Allowed: {', '.join(VIDEO_EXT)}")
            st.stop()
        source = p
        src_name = os.path.basename(p)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error("Could not open the source.")
        st.stop()

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = int(h * line_pos)
    counter = LineCounter(line_y, in_dir)
    fps_meter = FPSMeter()

    st.session_state.events = []
    hist = {"people": [], "ins": [], "outs": []}
    peak = 0
    n_frame = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        res = model.track(frame, persist=True, classes=[0], conf=conf, verbose=False, tracker="bytetrack.yaml")
        boxes = res[0].boxes
        now = len(boxes)
        peak = max(peak, now)

        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.int().cpu().tolist()
            for tid, box in zip(ids, xyxy):
                event = counter.update(tid, (box[1] + box[3]) // 2)
                if event:
                    st.session_state.events.append({
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "event": event,
                        "track_id": tid,
                        "total_in": counter.count_in,
                        "total_out": counter.count_out,
                    })
                draw_box(frame, box, tid)

        draw_line(frame, line_y)
        fps = fps_meter.tick()
        frame_ph.image(frame, channels="BGR", width="stretch")
        show_metrics(counter.count_in, counter.count_out, now, fps, peak)
        st.session_state.summary = (counter.count_in, counter.count_out, now, fps, peak)
        st.session_state.last = {"type": "video",
                                 "total": counter.count_in + counter.count_out,
                                 "in": counter.count_in, "out": counter.count_out,
                                 "source": src_name}

        n_frame += 1
        if n_frame % SAMPLE_EVERY == 0:
            hist["people"].append(now)
            hist["ins"].append(counter.count_in)
            hist["outs"].append(counter.count_out)
            for k in hist:
                hist[k] = hist[k][-MAX_POINTS:]
            if n_frame % (SAMPLE_EVERY * 6) == 0:
                render_charts(hist)

    cap.release()
    st.session_state.hist = hist
    render_charts(hist)
    st.success("Finished.")

# ---------------- Event log ----------------
if st.session_state.events:
    st.subheader("Crossing log")
    df = pd.DataFrame(st.session_state.events)
    st.dataframe(df, width="stretch")
    st.download_button("Download CSV", df.to_csv(index=False), "log.csv", "text/csv")

# ---------------- Accuracy test ----------------
st.divider()
st.subheader("Accuracy Test")

last = st.session_state.last
if last is None:
    st.info("Run an image or video first, then compare the result with your manual (actual) count.")
else:
    st.caption(f"Source: {last['source']}")
    rows = []
    if last["type"] == "image":
        manual_total = st.number_input("Actual count (how many people are in the image?)",
                                       min_value=0, max_value=10000, value=0, step=1)
        rows.append(("People", manual_total, last["total"]))
    else:
        a, b = st.columns(2)
        manual_in = a.number_input("Actual IN count", 0, 10000, 0, 1)
        manual_out = b.number_input("Actual OUT count", 0, 10000, 0, 1)
        rows.append(("IN", manual_in, last["in"]))
        rows.append(("OUT", manual_out, last["out"]))
        rows.append(("Total crossings", manual_in + manual_out, last["in"] + last["out"]))

    if st.button("✅ Calculate accuracy"):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for name, manual, system in rows:
            st.session_state.tests.append({
                "time": stamp,
                "source": last["source"],
                "metric": name,
                "manual": manual,
                "system": system,
                "error": abs(system - manual),
                "accuracy_%": round(accuracy(manual, system), 1),
            })
        cols = st.columns(len(rows))
        for col, (name, manual, system) in zip(cols, rows):
            col.metric(f"{name} accuracy", f"{accuracy(manual, system):.1f}%")
            col.caption(f"Manual {manual} vs System {system}")

if st.session_state.tests:
    tdf = pd.DataFrame(st.session_state.tests)

    st.markdown("**Test summary**")
    s1, s2, s3 = st.columns(3)
    s1.metric("Average accuracy", f"{tdf['accuracy_%'].mean():.1f}%")
    s2.metric("Best test", f"{tdf['accuracy_%'].max():.1f}%")
    s3.metric("Tests run", len(tdf))

    st.markdown("**Test history**")
    st.dataframe(tdf, width="stretch")

    labels = [f"T{i + 1:02d} {m}" for i, m in enumerate(tdf["metric"])]
    g1, g2 = st.columns(2)
    g1.markdown("**Manual vs System count**")
    g1.bar_chart(pd.DataFrame({"Manual": tdf["manual"].values,
                               "System": tdf["system"].values}, index=labels),stack=False)
    g2.markdown("**Accuracy per test (%)**")
    g2.bar_chart(pd.DataFrame({"Accuracy %": tdf["accuracy_%"].values}, index=labels))

    d1, d2 = st.columns(2)
    d1.download_button("Download accuracy CSV", tdf.to_csv(index=False),
                       "accuracy_results.csv", "text/csv")
    if d2.button("🗑 Clear test history"):
        st.session_state.tests = []
        st.rerun()
