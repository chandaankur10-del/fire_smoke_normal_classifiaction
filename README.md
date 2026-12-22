# Fire, Smoke & Normal Webcam Classifier (TensorFlow Lite)

## Files to place in the GitHub repository root

- `app.py`
- `requirements.txt`
- `fire_smoke_model_int8.tflite` (generated from your trained Keras model)

## Important: generate the TFLite model first

The `.tflite` file is not created by this package. Run the INT8 conversion notebook/code using your original Keras model and representative images from all three classes. Then put `fire_smoke_model_int8.tflite` beside `app.py`.

The app expects:
- Input image shape: `1 x 224 x 224 x 3`
- Three output scores in this order: `Fire`, `Normal`, `Smoke`
- INT8 input and output, as configured in the conversion code

The app reads the model's quantization scale and zero-point automatically. It does not apply ResNet50 preprocessing again because the supplied Keras architecture contains the ResNet50 preprocessing layer.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Push the three files to a GitHub repository.
2. Open Streamlit Community Cloud and create an app from that repository.
3. Set the main file to `app.py`.
4. Deploy, open the HTTPS app, and allow camera access.

## Model size

Check the `.tflite` file size after conversion. The INT8 conversion may or may not reach 25 MB; verify the actual file size. If it is still over 25 MB, use a model architecture with fewer parameters or a smaller input/base network rather than assuming quantization guarantees that size.

## Safety

This is a visual classification demo, not a certified fire detection or alarm system.
