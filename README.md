# BremenHackathon2019

Hackathon prototype from November 2019: recognise American Sign Language letters from a webcam and speak them, so a speech-impaired person could command a voice assistant.

Status: unmaintained prototype. The classifier was only trained on three letters (A, B, C).

## Stack

Python, TensorFlow 1.14, Keras, OpenCV, gTTS. Versions are in `requirements.txt`.

## Running

Not verified. Large model files are stored with Git LFS.

```sh
git lfs pull
pip install -r requirements.txt
```

The scripts use relative paths and import `utils` from the hand detector in `handtracking/`. The training images are not included (`classification.py` expects them under `data/asl_alphabet_train/`).

## Layout

| Path | Content |
|---|---|
| `handrecognition.py`, `rectangular.py` | hand detection scripts |
| `signclassification/` | letter classifier, trained models, text to speech, project write-up |
| `handtracking/` | third-party SSD hand detector |
| `makethisplease/` | pycocotools build files |

## Credits

Team project: commits by Olusanmi Hundogan, theparthshukla and Filippo Libardi.

`handtracking/` comes from Victor Dibia's hand tracking project (TensorFlow object detection, Egohands dataset) and keeps its own Apache 2.0 licence and README. `makethisplease/pycocotools/` is the COCO API tooling.

No licence has been chosen for the rest of the repository.
