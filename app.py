from pathlib import Path
import threading

import av
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

MODEL_PATH = Path(__file__).parent / "fire_smoke_model_int8.tflite"
CLASS_NAMES = ["Fire", "Normal", "Smoke"]
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Fire, Smoke & Normal Classifier",
    page_icon="🔥",
    layout="wide",
)

@st.cache_resource
def load_interpreter():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}. Convert your Keras model to INT8 TFLite "
            "and place the .tflite file beside app.py."
        )

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if tuple(input_details[0]["shape"][1:3]) != IMAGE_SIZE:
        raise ValueError(
            f"Expected model input size 224x224; got {input_details[0]['shape']}."
        )

    return interpreter, input_details, output_details

try:
    interpreter, input_details, output_details = load_interpreter()
except Exception as exc:
    st.error(f"Could not load the TFLite model: {exc}")
    st.stop()

# A single interpreter is shared by the Streamlit session and webcam processor.
inference_lock = threading.Lock()


def run_prediction(rgb_frame: np.ndarray):
    image = Image.fromarray(rgb_frame).convert("RGB").resize(IMAGE_SIZE)
    input_data = np.asarray(image, dtype=np.float32)[None, ...]

    input_info = input_details[0]
    input_dtype = input_info["dtype"]

    # Quantize float pixel values into the model's expected INT8 input range.
    if input_dtype == np.int8 or input_dtype == np.uint8:
        scale, zero_point = input_info["quantization"]
        if scale == 0:
            raise ValueError("Invalid input quantization scale in TFLite model.")
        input_data = np.round(input_data / scale + zero_point)
        limits = np.iinfo(input_dtype)
        input_data = np.clip(input_data, limits.min, limits.max)
        input_data = input_data.astype(input_dtype)
    else:
        input_data = input_data.astype(input_dtype)

    with inference_lock:
        interpreter.set_tensor(input_info["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0]

    # Dequantize INT8/UINT8 output to floating-point scores.
    output_info = output_details[0]
    if output.dtype in (np.int8, np.uint8):
        scale, zero_point = output_info["quantization"]
        if scale:
            output = (output.astype(np.float32) - zero_point) * scale
        else:
            output = output.astype(np.float32)
    else:
        output = output.astype(np.float32)

    scores = np.asarray(output, dtype=np.float32).reshape(-1)
    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {len(scores)} scores; expected {len(CLASS_NAMES)}."
        )

    # Softmax models normally return probabilities. Normalize defensively
    # in case the exported model returns logits or rounded quantized scores.
    if np.any(scores < 0) or not np.isclose(float(scores.sum()), 1.0, atol=0.05):
        exp_scores = np.exp(scores - np.max(scores))
        scores = exp_scores / exp_scores.sum()
    else:
        scores = scores / scores.sum()

    index = int(np.argmax(scores))
    return CLASS_NAMES[index], float(scores[index]), scores


class FireSmokeProcessor(VideoProcessorBase):
    def recv(self, frame):
        image = frame.to_image().convert("RGB")
        try:
            label, confidence, _ = run_prediction(np.asarray(image))
            status = f"{label} | {confidence:.1%}"
        except Exception as exc:
            label = "Prediction error"
            status = f"{label}: {str(exc)[:100]}"

        colors = {
            "Fire": (255, 65, 65),
            "Smoke": (255, 170, 50),
            "Normal": (70, 220, 110),
        }
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 48), fill=(20, 20, 20))
        draw.text((14, 14), status, fill=colors.get(label, (255, 255, 255)))
        return av.VideoFrame.from_image(image)


st.title("🔥 Fire, Smoke & Normal Classification")
st.write(
    "Start the webcam to classify live frames using your quantized ResNet50 model."
)
st.warning(
    "Demonstration only: this image classifier is not a certified fire alarm "
    "and must not be used as the sole life-safety detection system."
)

rtc_configuration = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="fire-smoke-tflite",
    video_processor_factory=FireSmokeProcessor,
    rtc_configuration=rtc_configuration,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

st.caption(
    "Allow camera access in your browser. The predicted class and confidence "
    "are displayed on the live video. Click STOP to end the webcam stream."
)
