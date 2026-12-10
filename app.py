import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image

st.set_page_config(page_title="SurfaceGuard AI", layout="wide")

MODEL_PATH = "efficientnet_b0_unet_best.pth"
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = [
    (255, 60, 60),
    (60, 200, 255),
    (255, 210, 40),
    (190, 80, 255),
]

@st.cache_resource
def load_model():
    model = smp.Unet(
        encoder_name="timm-efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4,
    )
    weights = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model

st.title("SurfaceGuard AI")
st.write(
    "Upload an industrial surface image. The model predicts pixel masks "
    "for four defect categories."
)

upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if upload is not None:
    original = Image.open(upload).convert("RGB")
    original_array = np.asarray(original)
    width, height = original.size

    # Match the model's 128 x 800 training input shape.
    resized = original.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.BILINEAR,
    )
    image = np.asarray(resized).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image - mean) / std

    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

    try:
        model = load_model()
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.sigmoid(logits)

        # Resize probability masks to the uploaded image dimensions.
        probabilities = F.interpolate(
            probabilities,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0].numpy()

        overlay = original_array.astype(np.float32).copy()
        results = []

        for index, class_name in enumerate(CLASSES):
            mask = probabilities[index] > 0.5

            # Ignore very small predictions.
            if int(mask.sum()) < 100:
                mask[:] = False

            color = np.array(COLORS[index], dtype=np.float32)
            overlay[mask] = 0.55 * overlay[mask] + 0.45 * color

            results.append((class_name, mask.astype(np.uint8) * 255))

        left, right = st.columns(2)
        with left:
            st.image(original, caption="Uploaded image", use_container_width=True)
        with right:
            st.image(
                np.clip(overlay, 0, 255).astype(np.uint8),
                caption="Predicted defects overlay",
                use_container_width=True,
            )

        st.subheader("Predicted mask for each category")
        columns = st.columns(4)
        for column, (class_name, mask_image) in zip(columns, results):
            with column:
                st.image(mask_image, caption=class_name, use_container_width=True)

    except Exception as error:
        st.error(f"The model could not be loaded or run: {error}")
        st.info(
            "Check that the checkpoint file is in the repository's top level "
            "and that the app uses the same model architecture as training."
        )
