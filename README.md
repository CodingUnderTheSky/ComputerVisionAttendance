# Face Recognition Attendance System

A desktop attendance system built with Python, Tkinter, OpenCV Haar Cascade, and LBPH face recognition.

## Features

- Register students with numeric IDs and names.
- Capture face images from the webcam.
- Train an LBPH face recognition model.
- Track faces from the webcam and mark daily attendance.
- Save attendance logs as CSV files.

## Download (no setup required)

Don't want to install Python? Download the ready-to-run app:

**➡️ https://github.com/Hinsane5/ComputerVisionAttendance/releases/latest**

1. Download the file for your computer:
   - **Windows** → `AttendanceSystem-Windows.zip`
   - **Mac** → `AttendanceSystem-macOS.zip`
2. Unzip it.
3. Double-click `AttendanceSystem` to launch.

### First launch: bypass the security warning

The app is not code-signed, so your system shows a one-time warning the first
time you open it. This is expected — here is how to get past it:

- **Mac:** right-click (or Control-click) the app → **Open** → click **Open** again.
- **Windows:** on the "Windows protected your PC" screen, click **More info** → **Run anyway**.

> **Mac says "AttendanceSystem is damaged and can't be opened"?** That is macOS
> blocking the download, not a real problem. Open the Terminal app and run this
> once (drag the app onto the Terminal window to fill in the path):
>
> ```bash
> xattr -dr com.apple.quarantine /path/to/AttendanceSystem.app
> ```
>
> Then double-click the app again.

> The app asks for camera access on first use — click **Allow**. Your data
> (students, model, attendance logs) is saved in an `AttendanceSystem` folder in
> your home directory.

## Run from source (for developers)

The sections below are only needed if you want to run or modify the code
directly instead of using the downloadable app above.

### Requirements

- Python 3.11+
- Webcam access
- macOS, Windows, or Linux with a working OpenCV camera backend
- `opencv-contrib-python`, required for `cv2.face.LBPHFaceRecognizer_create`

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

For model evaluation and confusion matrix plotting, install the optional evaluation dependencies:

```bash
pip install scikit-learn matplotlib seaborn
```

### Run

```bash
python main.py
```

## Usage

1. Enter a numeric student ID and name.
2. Click `Take Images` and wait until face samples are captured.
3. Click `Train Model`.
4. Click `Track & Mark Attendance` to recognize a student and save attendance.

## Model Evaluation

Use `tools/evaluate_model.py` to capture labeled test images and evaluate the trained LBPH model.

Capture 50 test images for label `1` (saved to `TestingImage/` by default, or pass `--test_dir` to use another folder):

```bash
python tools/evaluate_model.py --capture_label 1
```

Evaluate on the test folder:

```bash
python tools/evaluate_model.py --test_dir TestingImage --verbose --plot_matrix
```

Useful flags:

- `--test_dir` — folder containing `prefix.<ID>.<n>.jpg` images (default: `TestingImage`).
- `--threshold` — LBPH confidence threshold; lower is stricter (default: `55`).
- `--preprocessed` — skip Haar face detection and CLAHE/blur for pre-cropped face images (200x200 images are already auto-detected as preprocessed).
- `--verbose` — print per-file predictions and confidence scores.
- `--plot_matrix` — show the confusion matrix heatmap (requires `matplotlib` and `seaborn`).
- `--capture_label` — open the webcam and capture 50 test samples into `--test_dir`.
- `--capture_prefix` — filename prefix for captured images (default: `camera`).

## Generated Files

The app creates these runtime files locally:

- `TrainingImage/` stores captured training face images.
- `TestingImage/` stores captured labeled test images (created by `tools/evaluate_model.py`).
- `TrainingImageLabel/Trainner.yml` stores the trained OpenCV model.
- `StudentDetails/StudentDetails.csv` stores registered student data.
- `Attendance/Attendance_YYYY-MM-DD.csv` stores attendance logs.

By default, runtime files under `Attendance/`, `StudentDetails/`, `TrainingImage/`, `TrainingImageLabel/`, and `TestingImage/` are ignored by Git because they can contain personal data and generated model output.

## Notes

- Keep `haarcascade_frontalface_default.xml` in the project root.
- If tracking fails with an invalid model error, click `Train Model` again to rebuild the model.
