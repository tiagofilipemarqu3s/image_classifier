"""
CIFAR-10 Image Classifier - Streamlit app

Upload one or more images, get the predicted class with the probability
for each of the 10 classes, and tell the app if the guess was right.
The app keeps a live score (accuracy and loss) from that feedback.

Run locally:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# NOTE TO SELF:
#   same class order as in training (CIFAR-10 official order)
#   model file must sit next to app.py

MODEL_PATH = "my_cnn_best.keras"
IMAGE_SIZE = (32, 32)
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
ANIMALS = ['bird', 'cat', 'deer', 'dog', 'frog', 'horse']
VEHICLES = ['airplane', 'automobile', 'ship', 'truck']
TEST_ACCURACY = 0.870   # from Part 5 of the notebook (10,000 test images)


# NOTE TO SELF:
#   load the model ONCE and keep it in memory
#   (without the cache, Streamlit would reload it on every click)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)   # compile=False: only predicting, no training


# NOTE TO SELF:
#   uploaded photo -> same preprocessing as in training:
#   RGB -> crop to square + resize to 32x32 -> scale pixels 0-1

def preprocess(image):
    image = image.convert("RGB")                 # PNGs can have a 4th (transparency) channel
    image = ImageOps.fit(image, IMAGE_SIZE)      # centre-crop to a square, then resize to 32x32
    return np.array(image, dtype="float32") / 255.0


# NOTE TO SELF:
#   feedback lives in session_state = the app's short-term memory
#   one entry per image -> changing an answer replaces it, never double-counts
#   resets when the page is refreshed

if "feedback" not in st.session_state:
    st.session_state.feedback = {}


# ---------------------------------------------------------------- intro
st.set_page_config(page_title="What's in front of you?", page_icon="🐾")

st.title("🐾 Hi animal lover (and vehicle spotter)!")
st.write(
    "Want to know what you have in front of you? Upload a photo and I'll guess it.  \n"
    f"I know **6 animals**: {', '.join(ANIMALS)}.  \n"
    f"And **4 vehicles**: {', '.join(VEHICLES)}."
)
st.caption("Tip: photos with one clear subject in the centre work best. "
           "I look at every image at 32 x 32 pixels, the size I was trained on.")

model = load_model()

uploaded_files = st.file_uploader(
    "Upload one or more photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True
)

# ---------------------------------------------------------------- predictions + feedback
if uploaded_files:
    # NOTE TO SELF:
    #   preprocess all images -> one batch -> one predict call (faster than one by one)
    images = [Image.open(file) for file in uploaded_files]
    batch = np.stack([preprocess(image) for image in images])
    all_probabilities = model.predict(batch, verbose=0)

    for file, image, probabilities in zip(uploaded_files, images, all_probabilities):
        key = getattr(file, "file_id", file.name)   # unique id for this upload
        best = int(np.argmax(probabilities))
        guess = CLASS_NAMES[best]

        st.divider()
        left, right = st.columns([1, 2])

        with left:
            st.image(image, caption=file.name, width="stretch")
            with st.expander("What I actually see"):
                small = ImageOps.fit(image.convert("RGB"), IMAGE_SIZE)
                st.image(small.resize((128, 128), Image.NEAREST), caption="32 x 32 pixels")

        with right:
            st.subheader(f"I think it's a **{guess}** ({probabilities[best]:.0%} sure)")
            chart_data = pd.DataFrame({"class": CLASS_NAMES, "probability": probabilities})
            st.bar_chart(chart_data, x="class", y="probability", horizontal=True, height=260)

            # NOTE TO SELF:
            #   ask: right or wrong?
            #   wrong -> ask for the real class (needed to calculate loss)
            #   loss for 1 image = -log(probability the model gave to the REAL class)
            answer = st.radio("Did I get it right?", ["Yes 🎉", "No 🙈"],
                              index=None, horizontal=True, key=f"answer_{key}")

            true_class = None
            if answer == "Yes 🎉":
                true_class = guess
            elif answer == "No 🙈":
                other_classes = [c for c in CLASS_NAMES if c != guess]
                true_class = st.selectbox("Oops! What is it really?", other_classes,
                                          index=None, placeholder="Pick the right one",
                                          key=f"true_{key}")

            if true_class is not None:
                true_index = CLASS_NAMES.index(true_class)
                st.session_state.feedback[key] = {
                    "image": file.name,
                    "guess": guess,
                    "real": true_class,
                    "correct": guess == true_class,
                    "confidence": round(float(probabilities[best]), 3),
                    "loss": round(float(-np.log(max(probabilities[true_index], 1e-7))), 3),
                }
                if guess == true_class:
                    st.success("Nice, one more point for me!")
                else:
                    st.info(f"Thanks! I gave **{true_class}** only {probabilities[true_index]:.0%}. "
                            "I'll note that.")

# ---------------------------------------------------------------- scoreboard (sidebar)
with st.sidebar:
    st.header("📊 My live score")
    feedback = pd.DataFrame(st.session_state.feedback.values())

    if feedback.empty:
        st.write("Tell me if my guesses are right and I'll keep score here.")
    else:
        rated = len(feedback)
        accuracy = feedback["correct"].mean()
        average_loss = feedback["loss"].mean()

        st.metric("Images rated", rated)
        st.metric("Accuracy", f"{accuracy:.0%}",
                  delta=f"{(accuracy - TEST_ACCURACY) * 100:+.0f} pts vs test set",
                  help=f"Share of my guesses you marked as right. On the 10,000 test images I scored {TEST_ACCURACY:.0%}.")
        st.metric("Average loss", f"{average_loss:.2f}", delta_color="off",
                  help="How surprised I was by the real answer. Low = I gave the real class a high probability. "
                       "0 is perfect; a 10% guess on the real class gives 2.30.")

        st.dataframe(feedback[["image", "guess", "real", "correct", "loss"]],
                     hide_index=True, width="stretch")

        st.download_button("Download feedback (CSV)", feedback.to_csv(index=False),
                           file_name="feedback.csv", mime="text/csv")

        # NOTE TO SELF:
        #   reset = empty the score AND clear the Yes/No answers,
        #   otherwise the answers still on screen would be counted again
        if st.button("Reset score"):
            st.session_state.feedback = {}
            for widget_key in list(st.session_state.keys()):
                if widget_key.startswith(("answer_", "true_")):
                    del st.session_state[widget_key]
            st.rerun()

    st.caption("Feedback is kept for this session only and resets when the page is refreshed.")
