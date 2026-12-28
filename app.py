from pathlib import Path
import threading

import av
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageDraw
from streamlit_webrtc import (
    RTCConfiguration,
    VideoProcessorBase,
    webrtc_streamer
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = Path(__file__).parent / "fire_smoke_model_int8.tflite"

CLASS_NAMES = ["Fire", "Normal", "Smoke"]

IMAGE_SIZE = (224, 224)


st.set_page_config(
    page_title="Fire, Smoke & Normal Classifier",
    page_icon="🔥",
    layout="wide",
)


# ==========================================
# LOAD TFLITE MODEL
# ==========================================

@st.cache_resource
def load_interpreter():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}. "
            "Put the trained INT8 TFLite model "
            "in the same folder as app.py."
        )

    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        num_threads=2
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if tuple(input_details[0]["shape"][1:3]) != IMAGE_SIZE:
        raise ValueError(
            f"Expected model input size 224x224; "
            f"got {input_details[0]['shape']}."
        )

    return interpreter, input_details, output_details


try:

    interpreter, input_details, output_details = load_interpreter()

except Exception as exc:

    st.error(f"Could not load the TFLite model: {exc}")
    st.stop()


inference_lock = threading.Lock()


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def run_prediction(rgb_frame: np.ndarray):

    image = (
        Image.fromarray(rgb_frame)
        .convert("RGB")
        .resize(IMAGE_SIZE)
    )

    data = np.asarray(
        image,
        dtype=np.float32
    )[None, ...]

    info = input_details[0]

    dtype = info["dtype"]

    if dtype in (np.int8, np.uint8):

        scale, zero_point = info["quantization"]

        if scale == 0:
            raise ValueError(
                "Model input quantization scale is zero."
            )

        data = np.clip(
            np.round(data / scale + zero_point),
            np.iinfo(dtype).min,
            np.iinfo(dtype).max
        ).astype(dtype)

    else:

        data = data.astype(dtype)


    # Run model inference safely

    with inference_lock:

        interpreter.set_tensor(
            info["index"],
            data
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            output_details[0]["index"]
        )[0]


    # Convert output to float

    out_info = output_details[0]

    if output.dtype in (np.int8, np.uint8):

        scale, zero_point = out_info["quantization"]

        output = (
            output.astype(np.float32) - zero_point
        ) * scale

    else:

        output = output.astype(np.float32)


    scores = np.asarray(
        output,
        dtype=np.float32
    ).reshape(-1)


    if scores.size != len(CLASS_NAMES):

        raise ValueError(
            f"Model returned {scores.size} outputs; "
            "expected 3 (Fire, Normal, Smoke)."
        )


    # Convert logits to probabilities if necessary

    if (
        np.any(scores < 0)
        or not np.isclose(
            float(scores.sum()),
            1.0,
            atol=0.05
        )
    ):

        scores = np.exp(
            scores - np.max(scores)
        )


    total = float(scores.sum())

    if not np.isfinite(total) or total <= 0:

        raise ValueError(
            "Model returned invalid prediction scores."
        )


    scores = scores / total

    index = int(np.argmax(scores))

    return (
        CLASS_NAMES[index],
        float(scores[index])
    )


# ==========================================
# VIDEO PROCESSOR
# ==========================================

class FireSmokeProcessor(VideoProcessorBase):

    def __init__(self):

        self.frame_count = 0

        self.last_status = (
            "Waiting for camera frames..."
        )


    def recv(self, frame):
        rgb = frame.to_ndarray(format="rgb24")
        print("VIDEO FRAME RECEIVED:", rgb.shape, flush=True)
        self.frame_count += 1


        # Run prediction

        try:

            label, confidence = run_prediction(rgb)

            self.last_status = (
                f"{label} | Confidence: {confidence:.1%}"
            )

            text_color = {

                "Fire": (255, 75, 75),

                "Smoke": (255, 190, 65),

                "Normal": (90, 235, 130)

            }[label]


        except Exception as exc:

            self.last_status = (
                f"Prediction error: {str(exc)[:100]}"
            )

            text_color = (255, 255, 255)


        # Display video and prediction

        image = Image.fromarray(rgb)

        draw = ImageDraw.Draw(image)


        # Prediction background

        draw.rectangle(
            (0, 0, image.width, 58),
            fill=(15, 18, 25)
        )


        # Prediction text

        draw.text(
            (14, 10),
            self.last_status,
            fill=text_color
        )


        # Frame counter

        draw.text(
            (14, 34),
            f"Live frames received: {self.frame_count}",
            fill=(220, 225, 235)
        )


        # Return processed video frame

        return av.VideoFrame.from_ndarray(
            np.asarray(image),
            format="rgb24"
        )


# ==========================================
# STREAMLIT INTERFACE
# ==========================================

st.title(
    "🔥 Fire, Smoke & Normal Classification"
)

st.write(
    "Allow camera access to classify live webcam "
    "frames with the TensorFlow Lite model."
)


st.warning(
    "Demonstration only. This classifier is not "
    "a certified fire alarm and must not be used "
    "as the sole life-safety detection system."
)


# ==========================================
# WEBRTC CONFIGURATION
# ==========================================

ice_servers = [
    {
        "urls": [
            "stun:stun.l.google.com:19302",
            "stun:stun1.l.google.com:19302",
            "stun:stun.relay.metered.ca:80"
        ]
    }
]

rtc_configuration = RTCConfiguration({
    "iceServers": ice_servers
})


# ==========================================
# OPTIONAL TURN SERVER
# ==========================================

# ==========================================
# TURN SERVER CONFIGURATION
# ==========================================

ice_servers = [
    {
        "urls": [
            "stun:stun.relay.metered.ca:80"
        ]
    }
]

try:
    turn_urls = st.secrets.get("TURN_URLS", [])
    turn_username = st.secrets.get("TURN_USERNAME", "")
    turn_credential = st.secrets.get("TURN_CREDENTIAL", "")

except Exception:
    turn_urls = []
    turn_username = ""
    turn_credential = ""

if turn_urls and turn_username and turn_credential:

    ice_servers.append({
        "urls": turn_urls,
        "username": turn_username,
        "credential": turn_credential
    })

else:
    st.warning("TURN server credentials are not configured.")

rtc_configuration = RTCConfiguration({
    "iceServers": ice_servers
})

# ==========================================
# START WEBCAM
# ==========================================

ctx = webrtc_streamer(

    key="fire-smoke-tflite",

    video_processor_factory=FireSmokeProcessor,

    rtc_configuration=rtc_configuration,

    media_stream_constraints={

        "video": True,

        "audio": False

    },

    async_processing=True

)


# ==========================================
# CAMERA STATUS
# ==========================================

if ctx.state.playing:

    st.success(
        "Camera stream is running. "
        "Look at the top of the video for "
        "the classification and confidence."
    )

else:

    st.info(
        "Click START, allow camera permission, "
        "and wait for the live video to appear."
    )


# ==========================================
# FOOTER
# ==========================================

st.caption(

    "If the video remains blank, check browser "
    "camera permission and try Chrome or Edge. "
    "A restrictive network may also block WebRTC; "
    "test on another network."

)
