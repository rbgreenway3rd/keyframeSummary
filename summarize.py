"""
End-to-end keyframe -> caption -> summary pipeline.

Features:
- Uses your existing scene-based keyframe extraction (sharpness, YOLO filtering).
- Saves keyframes to disk (keyframe_scene{n}.jpg).
- Loads BLIP-2 (HuggingFace `transformers`) to caption each keyframe.
- Aggregates scene captions into a daily summary using OpenAI (if OPENAI_API_KEY set).
- Falls back to a simple heuristic summary if no OpenAI key is provided.

Notes:
- BLIP-2 models can be large and require a GPU for practical speed/VRAM.
  You can change BLIP_MODEL_NAME to a smaller variant if needed.
- If you prefer to use GPT-4/GPT-4o-Vision for captions+aggregation via API,
  swap out the BLIP-2 captioning step and send images to the API.

Usage:
1. pip install -r requirements.txt  (see README block below for deps)
2. Set OPENAI_API_KEY in your environment if you want the aggregated
   natural-language daily summary produced by OpenAI.
3. python keyframe_to_summary.py

"""

import os
import sys
import time
import cv2
import numpy as np
from scenedetect import detect, ContentDetector
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from sklearn.cluster import KMeans
import torch
from PIL import Image

# Hugging Face BLIP-2
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# Optional OpenAI aggregator
try:
    import openai
except Exception:
    openai = None

# Load environment variables
from dotenv import load_dotenv
import os

load_dotenv()  # Loads variables from .env into environment
openai_api_key = os.getenv("OPENAI_API_KEY")

# -----------------------
# Config / Hyperparams
# -----------------------
VIDEO_PATH = '/home/rbgreenway/pictures/houseBuildTimelapse.mp4'
FRAMES_PER_SCENE = 3
YOLO_FILTER = True
SHARPNESS_THRESHOLD = 80.0
KEYFRAME_OUTPUT_DIR = 'keyframes'
# BLIP_MODEL_NAME = os.environ.get('BLIP_MODEL_NAME', 'Salesforce/blip2-opt-2.7b')
# Try smaller if you don't have a big GPU: 'Salesforce/blip2-flan-t5-xl' or others
BLIP_MODEL_NAME = os.environ.get('BLIP_MODEL_NAME', 'Salesforce/blip2-flan-t5-xl')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# OpenAI text model for aggregation (if API key set and openai installed)
OPENAI_MODEL = os.environ.get('OPENAI_MODEL', 'gpt-3.5-turbo')

# -----------------------
# Utility / extractor
# -----------------------

def detect_scenes(video_path):
    return detect(video_path, ContentDetector())


def sample_frames_from_scene(cap, start_frame, end_frame, num_samples):
    total_frames = max(end_frame - start_frame, 0)
    if total_frames <= 0:
        return []
    step = max(total_frames // num_samples, 1)
    frames = []
    for f in range(start_frame, end_frame, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if ret:
            frames.append((f, frame))
    return frames


def variance_of_laplacian(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def filter_sharp_frames(frames_with_idx, threshold):
    filtered = [(i, f) for (i, f) in frames_with_idx if variance_of_laplacian(f) >= threshold]
    return filtered


def extract_features(frames, model):
    # frames: list of OpenCV BGR arrays
    feats = []
    for f in frames:
        img = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (299, 299))
        x = np.expand_dims(img, axis=0)
        x = preprocess_input(x)
        feat = model.predict(x, verbose=0)
        feats.append(feat.flatten())
    return np.array(feats)


def pick_representative_frame(frames, features):
    # frames: list of BGR frames
    if len(frames) == 0:
        return None
    if len(frames) == 1:
        return frames[0]
    kmeans = KMeans(n_clusters=1, n_init=5)
    kmeans.fit(features)
    idx = np.argmin(np.linalg.norm(features - kmeans.cluster_centers_[0], axis=1))
    return frames[idx]


def detect_new_object_in_scene(frames, yolo_model):
    prev_labels = set()
    for (idx, frame) in frames:
        # yolov5 accepts numpy arrays (BGR) but expects RGB; torch.hub wrapper handles BGR->RGB internally for numpy
        results = yolo_model(frame)
        try:
            labels = set(results.pandas().xyxy[0]['name'].tolist())
        except Exception:
            labels = set()
        if not labels.issubset(prev_labels):
            return frame
        prev_labels |= labels
    return None

# -----------------------
# Captioning with BLIP-2
# -----------------------

def load_blip(model_name=BLIP_MODEL_NAME, device=DEVICE):
    print(f"Loading BLIP-2 model '{model_name}' on {device} (this can be slow)...")
    processor = Blip2Processor.from_pretrained(model_name)
    model = Blip2ForConditionalGeneration.from_pretrained(model_name).to(device)
    return processor, model


def caption_image_blip(image_path, processor, model, device=DEVICE, max_new_tokens=128):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors='pt').to(device)
    gen = model.generate(**inputs, max_new_tokens=max_new_tokens)
    caption = processor.decode(gen[0], skip_special_tokens=True)
    return caption

# -----------------------
# Aggregation (OpenAI or fallback)
# -----------------------

def openai_aggregate(scene_texts, openai_api_key=None, model=OPENAI_MODEL):
    if openai is None:
        raise RuntimeError('openai package not installed')
    if openai_api_key is None:
        openai_api_key = os.environ.get('OPENAI_API_KEY')
    if openai_api_key is None:
        raise RuntimeError('No OpenAI API key provided')
    openai.api_key = openai_api_key

    prompt = (
        'You are a construction site progress reporter.\n'
        'Given the following chronological scene descriptions from a time-lapse video, produce:\n'
        '1) A one-paragraph executive summary of the day\n'
        '2) A bulleted list of the major changes and events in chronological order\n\n'
        'Scene descriptions:\n' + '\n'.join(f"Scene {i+1}: {s}" for i, s in enumerate(scene_texts)) + '\n\n'
        'Write clear, concise, factual statements and call out any uncertainties.\n'
    )

    # Use chat completions if available, otherwise completions
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.2,
        )
        return response.choices[0].message['content'].strip()
    except Exception:
        response = openai.Completion.create(
            engine=model,
            prompt=prompt,
            max_tokens=512,
            temperature=0.2,
        )
        return response.choices[0].text.strip()


def heuristic_aggregate(scene_texts):
    # Very simple heuristic: join sentences, dedupe short phrases, and produce bullets.
    joined = '\n'.join(f"Scene {i+1}: {s}" for i, s in enumerate(scene_texts))
    # naive executive summary: count common verbs/objects
    # This is intentionally simple fallback.
    exec_sum = ' | '.join(scene_texts[:3]) + (' ...' if len(scene_texts) > 3 else '')
    bullets = ['- ' + s for s in scene_texts]
    return f"EXECUTIVE SUMMARY:\n{exec_sum}\n\nDETAILS:\n" + '\n'.join(bullets)

# -----------------------
# Main end-to-end
# -----------------------

def run_end_to_end(video_path=VIDEO_PATH, output_dir=KEYFRAME_OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    scenes = detect_scenes(video_path)
    print(f"Detected {len(scenes)} scenes.")

    # Load models
    inception = InceptionV3(include_top=False, pooling='avg')
    yolo_model = None
    if YOLO_FILTER:
        print('Loading YOLOv5 model...')
        yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

    # BLIP
    processor = model_blip = None
    try:
        processor, model_blip = load_blip()
    except Exception as e:
        print('WARNING: BLIP-2 model could not be loaded:', e)
        print('You can still run the pipeline but captions will not be available.')

    scene_captions = []

    for i, (start, end) in enumerate(scenes):
        print(f"[Scene {i+1}] {start.get_timecode()} -> {end.get_timecode()}")
        frames_idxed = sample_frames_from_scene(cap, start.frame_num, end.frame_num, FRAMES_PER_SCENE)
        if not frames_idxed:
            print(' No frames sampled for scene, skipping.')
            continue

        # Sharpness filter
        frames_idxed = filter_sharp_frames(frames_idxed, SHARPNESS_THRESHOLD)
        if not frames_idxed:
            print(' All sampled frames were blurry, skipping scene.')
            continue

        # Semantic pick via YOLO
        selected_frame = None
        if yolo_model is not None:
            try:
                selected_frame = detect_new_object_in_scene(frames_idxed, yolo_model)
            except Exception as e:
                print(' YOLO error:', e)
                selected_frame = None

        # Deep feature pick otherwise
        if selected_frame is None:
            # pick by clustering the remaining frames
            frames_only = [f for (_, f) in frames_idxed]
            features = extract_features(frames_only, inception)
            rep = pick_representative_frame(frames_only, features)
            selected_frame = rep

        # Save selected frame
        if selected_frame is not None:
            out_path = os.path.join(output_dir, f'keyframe_scene{i+1}.jpg')
            cv2.imwrite(out_path, selected_frame)
            print(' Saved keyframe:', out_path)

            # Caption via BLIP if available
            caption = None
            if processor is not None and model_blip is not None:
                try:
                    caption = caption_image_blip(out_path, processor, model_blip)
                except Exception as e:
                    print(' BLIP caption error:', e)
                    caption = None

            if caption is None:
                # Optional lightweight fallback caption using simple heuristics
                caption = f"Image saved at {out_path}. (no caption)"

            scene_captions.append(caption)
        else:
            print(' No representative frame selected for scene.')

    # Aggregation
    print('\n---- Aggregating scene captions ----')
    for i, c in enumerate(scene_captions):
        print(f"Scene {i+1} caption: {c}")

    # Try OpenAI aggregation
    aggregated = None
    if openai is not None and os.environ.get('OPENAI_API_KEY'):
        try:
            aggregated = openai_aggregate(scene_captions)
        except Exception as e:
            print('OpenAI aggregation failed:', e)
            aggregated = None

    if aggregated is None:
        aggregated = heuristic_aggregate(scene_captions)

    # Save aggregated report
    report_path = os.path.join(output_dir, 'daily_summary.txt')
    with open(report_path, 'w', encoding='utf-8') as fh:
        fh.write(aggregated)

    print('\n=== AGGREGATED SUMMARY ===')
    print(aggregated)
    print('\nSaved summary to', report_path)


if __name__ == '__main__':
    start = time.time()
    run_end_to_end(VIDEO_PATH)
    print('Done in', round(time.time() - start, 1), 'seconds')


#
# Notes:
# - For BLIP-2, you need a compatible Hugging Face transformers version and a GPU with enough VRAM.
# - If you have limited GPU RAM, set BLIP_MODEL_NAME to a smaller model or run the captioning step on CPU (very slow).
# - To use OpenAI aggregation, set OPENAI_API_KEY in your environment.
#
# Example:
# export OPENAI_API_KEY="sk-..."
# python keyframe_to_summary.py
#
