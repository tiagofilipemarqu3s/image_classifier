# CIFAR-10 Image Classifier

A Convolutional Neural Network (CNN) built from scratch with TensorFlow/Keras that classifies images into the 10 CIFAR-10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. The model is served through a Streamlit web app where users upload one or more images and get a prediction with probabilities for every class.

## App features

- Upload one or many photos at once
- Predicted class with confidence, plus a probability chart for all 10 classes
- "What I actually see" view: the 32 x 32 image the model receives
- Feedback: the user marks each guess as right or wrong (and picks the real class if wrong)
- Live scoreboard: images rated, accuracy (compared with the 87.0% test accuracy) and average loss
- Download the feedback as CSV; feedback is kept for the current session only

## Results (test set, 10,000 unseen images)

| Metric | Score |
|---|---|
| Accuracy | 87.0% |
| Precision (macro) | 87.2% |
| Recall (macro) | 87.0% |
| F1-score (macro) | 86.9% |

## Project structure

```
cnn_app/
├── app.py                 # Streamlit app
├── my_cnn_best.keras      # trained model
├── requirements.txt       # Python libraries
├── README.md
└── test_images/           # sample images to try the app
cnn_project.ipynb          # data exploration, preprocessing, model, training, evaluation
```

## Run the app locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser at http://localhost:8501.

## Model

- Input: 32 x 32 RGB images, pixels scaled to 0-1
- Data augmentation: horizontal flip, 10% shift, 10% zoom (training only)
- 3 convolutional blocks (32, 64, 128 filters), each: Conv - BatchNorm - Conv - BatchNorm - MaxPool - Dropout
- Classifier: Flatten - Dense(256) - Dropout(0.5) - Dense(10, softmax)
- ~816,000 parameters
- Trained with Adam (lr 0.001, halved on plateau), batch size 64, early stopping on validation accuracy

## Limitations

Uploaded photos are reduced to 32 x 32 pixels, the size the model was trained on. Photos with one clear object in the centre work best. The weakest classes are cat and dog, which the model often confuses with each other.
