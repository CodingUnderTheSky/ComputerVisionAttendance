import os
import sys
import cv2
import numpy as np
from PIL import Image
import argparse
import time

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:
    plt = None
    sns = None

try:
    from sklearn.metrics import classification_report, confusion_matrix
except Exception:
    classification_report = None
    confusion_matrix = None

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASCADE_PATH = os.path.join(PROJECT_ROOT, 'haarcascade_frontalface_default.xml')
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, 'TrainingImageLabel', 'Trainner.yml')
DEFAULT_TRAIN_DIR = os.path.join(PROJECT_ROOT, 'TrainingImage')
DEFAULT_TEST_DIR = 'TestingImage'

FACE_SIZE = (200, 200)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
DEFAULT_THRESHOLD = 55
MIN_FACE_SIZE = (80, 80)
MIN_SHARPNESS = 45.0
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)


def create_recognizer():
    if not hasattr(cv2, 'face'):
        raise RuntimeError(
            'cv2.face is unavailable. Install opencv-contrib-python instead of opencv-python.'
        )
    return cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=8, grid_x=8, grid_y=8)


def preprocess(path, preprocessed=False):
    with Image.open(path) as img:
        gray = np.array(img.convert('L'), 'uint8')

    # Avoid double-detecting and double-filtering images that are already
    # cropped/preprocessed to FACE_SIZE (e.g. from capture_testing_images() or main.py).
    if preprocessed:
        if gray.shape != (FACE_SIZE[1], FACE_SIZE[0]):
            return cv2.resize(gray, FACE_SIZE)
        return gray

    if gray.shape == (FACE_SIZE[1], FACE_SIZE[0]):
        return gray

    if FACE_CASCADE.empty():
        raise FileNotFoundError(f'{CASCADE_PATH} not found or could not be loaded')

    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=MIN_FACE_SIZE)
    if len(faces) == 0:
        return None

    # choose largest detected face
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    return preprocess_face(gray, x, y, w, h)


def preprocess_face(gray, x, y, w, h):
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.12)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(gray.shape[1], x + w + pad_x)
    y2 = min(gray.shape[0], y + h + pad_y)

    face = gray[y1:y2, x1:x2]
    if face.size == 0:
        return None

    face = cv2.resize(face, FACE_SIZE)
    face = CLAHE.apply(face)
    return cv2.GaussianBlur(face, (3, 3), 0)


def capture_testing_images(true_label, target_dir=DEFAULT_TEST_DIR, sample_target=50, prefix='camera'):
    if true_label < 0:
        raise ValueError('true_label must be a non-negative integer.')

    if not prefix or '.' in prefix or '/' in prefix or '\\' in prefix:
        raise ValueError('prefix must be non-empty and cannot contain dots or path separators.')

    if FACE_CASCADE.empty():
        raise FileNotFoundError(f'{CASCADE_PATH} not found or could not be loaded')

    os.makedirs(target_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError('Could not open camera. Check permissions or close other camera apps.')

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Determine next available index for this prefix/label to avoid overwriting
    existing_indices = []
    for fn in os.listdir(target_dir):
        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        parts = fn.split('.')
        if len(parts) >= 3 and parts[0] == prefix and parts[1] == str(true_label):
            try:
                existing_indices.append(int(parts[2]))
            except ValueError:
                pass
    next_index = max(existing_indices) if existing_indices else 0

    created = 0
    frame_num = 0
    window_name = 'Capture Testing Images - Press Q to stop'
    cv2.namedWindow(window_name)
    start_time = time.time() + 3

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                raise RuntimeError('Camera stopped returning frames during capture.')

            frame_num += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=6,
                minSize=MIN_FACE_SIZE
            )

            face = None
            sharpness = None
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                face = preprocess_face(gray, x, y, w, h)
                if face is not None:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            if time.time() >= start_time and face is not None and created < sample_target:
                sharpness = cv2.Laplacian(face, cv2.CV_64F).var()
                if frame_num % 2 == 0 and sharpness >= MIN_SHARPNESS:
                    next_index += 1
                    created += 1
                    filename = f'{prefix}.{true_label}.{next_index}.jpg'
                    cv2.imwrite(os.path.join(target_dir, filename), face)
            
            status = f'Capture {created}/{sample_target} - Press Q to stop'
            if time.time() < start_time:
                status = f'Starting capture in {int(start_time - time.time()) + 1}'
            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            if face is not None and sharpness is not None:
                cv2.putText(frame, f'Sharpness: {sharpness:.1f}', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')) or created >= sample_target:
                break

        return created
    finally:
        cam.release()
        cv2.destroyAllWindows()


def load_model_or_train(recognizer):
    if os.path.isfile(DEFAULT_MODEL_PATH):
        recognizer.read(DEFAULT_MODEL_PATH)
        return recognizer

    if not os.path.isdir(DEFAULT_TRAIN_DIR):
        raise FileNotFoundError('No trained model and no TrainingImage/ directory to train from.')

    images = []
    labels = []
    for fn in sorted(os.listdir(DEFAULT_TRAIN_DIR)):
        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        parts = fn.split('.')
        if len(parts) < 3:
            continue
        try:
            label = int(parts[1])
        except ValueError:
            continue
        img_path = os.path.join(DEFAULT_TRAIN_DIR, fn)
        face = preprocess(img_path)
        if face is None:
            print(f'Skipping training image with no detected face: {fn}')
            continue
        images.append(face)
        labels.append(label)

    if len(images) == 0:
        raise RuntimeError('No training images found to build a model.')

    recognizer.train(images, np.array(labels))
    os.makedirs(os.path.dirname(DEFAULT_MODEL_PATH), exist_ok=True)
    recognizer.save(DEFAULT_MODEL_PATH)
    return recognizer


def evaluate(test_dir, threshold=DEFAULT_THRESHOLD, verbose=False, plot_matrix=False, preprocessed=False):
    if classification_report is None or confusion_matrix is None:
        raise RuntimeError('scikit-learn is required: pip install scikit-learn')

    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f'Test directory not found: {test_dir}')

    recognizer = create_recognizer()
    recognizer = load_model_or_train(recognizer)

    y_true = []
    y_pred = []

    for fn in sorted(os.listdir(test_dir)):
        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        parts = fn.split('.')
        if len(parts) < 3:
            print('Skipping (bad filename):', fn)
            continue
        try:
            true_label = str(int(parts[1]))
        except ValueError:
            print('Skipping (invalid label):', fn)
            continue

        img_path = os.path.join(test_dir, fn)
        face = preprocess(img_path, preprocessed=preprocessed)
        if face is None:
            pred = 'unknown'
            reason = 'no face detected'
            print(f'{fn}: true={true_label}, pred={pred}, {reason}')
            y_true.append(true_label)
            y_pred.append(pred)
            continue

        pred_label, conf = recognizer.predict(face)
        if conf < threshold:
            pred = str(pred_label)
            reason = 'matched'
        else:
            pred = 'unknown'
            reason = f'confidence too high ({conf:.2f})'

        y_true.append(true_label)
        y_pred.append(pred)

        if verbose:
            print(f'{fn}: true={true_label}, pred={pred}, conf={conf:.2f}, {reason}')

    if not y_true:
        raise RuntimeError(f'No valid test images found in {test_dir}.')

    labels = sorted(
        set(y_true) | set(y_pred),
        key=lambda x: (1, 0) if x == 'unknown' else (0, int(x))
    )
    print('\nClassification report:')
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print('Confusion matrix (rows=true, cols=pred):')
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print('Labels:', labels)
    print(cm)

    if plot_matrix:
        plot_confusion_matrix(cm, labels)


def plot_confusion_matrix(cm, labels):
    if plt is None or sns is None:
        print('matplotlib and seaborn are required to display the confusion matrix plot.')
        print('Install them with: pip install matplotlib seaborn')
        return

    sns.set_theme(font_scale=1.0)
    plt.figure(figsize=(6, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        linewidths=0.5,
        linecolor='gray'
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser(description='Evaluate LBPH model on a labeled TestingImage folder.')
    p.add_argument('--test_dir', default=DEFAULT_TEST_DIR, help='Folder with labeled test images (prefix.<ID>.<n>.jpg)')
    p.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD, help='Recognition threshold (lower is stricter)')
    p.add_argument('--verbose', action='store_true', help='Print per-file predictions and confidence values')
    p.add_argument('--plot_matrix', action='store_true', help='Display confusion matrix using matplotlib and seaborn')
    p.add_argument('--preprocessed', action='store_true', help='Skip Haar detection and CLAHE/blur (use for pre-cropped face images)')
    p.add_argument('--capture_label', type=int, help='Open camera and save 50 photos to --test_dir with this true label')
    p.add_argument('--capture_prefix', default='camera', help='Prefix for saved capture filenames')
    args = p.parse_args()

    try:
        if args.capture_label is not None:
            count = capture_testing_images(
                args.capture_label,
                target_dir=args.test_dir,
                prefix=args.capture_prefix
            )
            print(f'Saved {count} images to {args.test_dir} for label {args.capture_label}.')
        else:
            evaluate(
                args.test_dir,
                threshold=args.threshold,
                verbose=args.verbose,
                plot_matrix=args.plot_matrix,
                preprocessed=args.preprocessed
            )
    except Exception as e:
        print('Error:', e)
        sys.exit(1)


if __name__ == '__main__':
    main()
