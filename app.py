from pathlib import Path
import threading

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image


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

    # Run inference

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
# STREAMLIT INTERFACE
# ==========================================

st.title(
    "🔥 Fire, Smoke & Normal Classification"
)

st.write(
    "Capture an image using your webcam "
    "to classify Fire, Smoke or Normal "
    "using the TensorFlow Lite model."
)

st.warning(
    "Demonstration only. This classifier is not "
    "a certified fire alarm and must not be used "
    "as the sole life-safety detection system."
)


# ==========================================
# CAMERA INPUT
# ==========================================

st.subheader("📷 Camera Detection")

st.info(
    "Click the camera button below to open your webcam "
    "and capture an image."
)

camera_image = st.camera_input(
    "Capture an image"
)


# ==========================================
# IMAGE CLASSIFICATION
# ==========================================

if camera_image is not None:

    try:

        image = Image.open(
            camera_image
        ).convert("RGB")

        rgb_frame = np.asarray(image)

        st.subheader("Captured Image")

        st.image(
            image,
            caption="Camera Image",
            use_container_width=True
        )

        with st.spinner("Analyzing image..."):

            label, confidence = run_prediction(rgb_frame)

        st.subheader("Classification Result")

        if label == "Fire":

            st.error(
                f"🔥 FIRE DETECTED"
            )

        elif label == "Smoke":

            st.warning(
                f"💨 SMOKE DETECTED"
            )

        else:

            st.success(
                f"✅ NORMAL"
            )

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2%}"
        )

        st.progress(
            float(confidence)
        )

    except Exception as exc:

        st.error(
            f"Prediction error: {exc}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Fire, Smoke & Normal Classification | "
    "Powered by TensorFlow Lite and Streamlit"
)

st.caption(
    "This application is for demonstration purposes "
    "and is not a replacement for certified fire "
    "detection and alarm systems."
)
