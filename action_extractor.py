#!/usr/bin/env python3
import argparse
import os
import subprocess
import json
import concurrent.futures
import random

try:
    import cv2
    import torch
    import numpy as np
    from transformers import XCLIPProcessor, XCLIPModel
except ImportError:
    print("Please install requirements: pip install opencv-python torch numpy transformers")
    exit(1)

def extract_video_clip(input_path, output_path, start_time, duration=3.0):
    """Uses ffmpeg to extract a standard clip around the start time, statically cropped to 9:16. No audio."""
    cmd = [
        "ffmpeg", "-y", "-ss", str(start_time), "-i", input_path, 
        "-t", str(duration), "-vf", "crop=ih*9/16:ih", 
        "-c:v", "libx264", "-pix_fmt", "yuv420p", 
        "-an",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def extract_and_smart_crop(input_path, output_path, start_time, duration=5.0, track_faces=False):
    """Extracts a clip, applies a dynamic 9:16 tracking crop to follow action or faces, and saves it (No audio)."""
    # 1. Extract 16:9 clip (video only) to a temp file
    temp_clip = output_path.replace(".mp4", "_temp.mp4")
    cmd = [
        "ffmpeg", "-y", "-ss", str(start_time), "-i", input_path, 
        "-t", str(duration), 
        "-c:v", "libx264", "-pix_fmt", "yuv420p", 
        "-an", 
        temp_clip
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # 2. Analyze motion and calculate centers
    cap = cv2.VideoCapture(temp_clip)
    if not cap.isOpened():
        print(f"    [!] Warning: Failed to open temp clip {temp_clip}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    target_width = int(height * 9 / 16)
    
    motion_centers_x = []
    
    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        return
        
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    frames = [prev_frame]
    
    # Default center is the middle of the frame
    current_center_x = width // 2
    motion_centers_x.append(current_center_x)
    
    if track_faces:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if track_faces:
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
                x, y, w, h = largest_face
                current_center_x = x + w // 2
        else:
            # Calculate absolute difference between consecutive frames
            diff = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            
            # Find contours of moving areas
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                total_x = 0
                total_weight = 0
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > 500: # minimum pixel size to care
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            total_x += cx * area
                            total_weight += area
                
                if total_weight > 0:
                    current_center_x = int(total_x / total_weight)
            
        motion_centers_x.append(current_center_x)
        prev_gray = gray
        
    cap.release()
    
    # 3. Smooth the motion tracking (Gaussian Smoothing)
    # A Gaussian filter provides the smoothest cinematic camera movement.
    window_size = int(fps * 2.5)  # 2.5 seconds smoothing window for a very slow, smooth pan
    if window_size % 2 == 0:
        window_size += 1
        
    sigma = window_size / 6.0
    x_vals = np.linspace(-window_size // 2, window_size // 2, window_size)
    kernel = np.exp(-(x_vals**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel) # Normalize
    
    # Pad the motion centers to avoid edge effects (replicate edges)
    pad_size = window_size // 2
    padded_centers = np.pad(motion_centers_x, (pad_size, pad_size), mode='edge')
    
    # Apply convolution
    smoothed_centers_x = np.convolve(padded_centers, kernel, mode='valid').astype(int)
        
    # 4. Write cropped frames
    temp_cropped = output_path.replace(".mp4", "_cropped_no_audio.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_cropped, fourcc, fps, (target_width, height))
    
    for frame, cx in zip(frames, smoothed_centers_x):
        # Calculate crop bounds
        half_w = target_width // 2
        x1 = int(cx - half_w)
        x2 = int(cx + half_w)
        
        # Clamp to frame bounds
        if x1 < 0:
            x1 = 0
            x2 = target_width
        elif x2 > width:
            x2 = width
            x1 = width - target_width
            
        cropped_frame = frame[:, x1:x2]
        out.write(cropped_frame)
        
    out.release()
    
    # 5. Encode final cropped video (no audio)
    merge_cmd = [
        "ffmpeg", "-y",
        "-i", temp_cropped,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-an",
        output_path
    ]
    subprocess.run(merge_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # 6. Cleanup temp files
    try:
        os.remove(temp_clip)
        os.remove(temp_cropped)
    except Exception:
        pass

def parse_time(time_str):
    if not time_str:
        return None
    parts = list(map(float, time_str.split(':')))
    if len(parts) == 1:
        return parts[0]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0.0

def process_extraction_job(job_data):
    """Worker function for running extractions in parallel"""
    i, t, score, top_class_name, input_video, out_dir, static_duration, tracked_duration, track_faces = job_data
    
    name_clean = top_class_name.replace(" ", "_")
    
    static_dir = os.path.join(out_dir, "static")
    tracked_dir = os.path.join(out_dir, "tracked")
    
    # 1. Non-tracking 9:16 clip
    start_cut_static = max(0, t - (static_duration / 2.0))
    out_file_static = os.path.join(static_dir, f"action_{i+1:03d}_{start_cut_static:.1f}s_static_9x16_{name_clean}.mp4")
    print(f"  -> Extracting static 9:16 ({static_duration}s): {os.path.basename(out_file_static)}")
    extract_video_clip(input_video, out_file_static, start_cut_static, static_duration)
    
    # 2. Tracking 9:16 clip
    start_cut_tracked = max(0, t - (tracked_duration / 2.0))
    out_file_9x16 = os.path.join(tracked_dir, f"action_{i+1:03d}_{start_cut_tracked:.1f}s_9x16_{name_clean}_tracked.mp4")
    print(f"  -> Extracting tracked 9:16 ({tracked_duration}s): {os.path.basename(out_file_9x16)}")
    extract_and_smart_crop(input_video, out_file_9x16, start_cut_tracked, tracked_duration, track_faces=track_faces)

def main():
    parser = argparse.ArgumentParser(description="Action Scene Extractor (ML Version)")
    parser.add_argument("input_video", help="Path to input movie file")
    parser.add_argument("--out_dir", default="action_clips", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.1, help="Action probability threshold (0.0 to 1.0)")
    parser.add_argument("--gap", type=float, default=5.0, help="Minimum seconds between clips")
    parser.add_argument("--sample_interval", type=float, default=2.0, help="Seconds between sampled clips")
    parser.add_argument("--static_duration", type=float, default=3.0, help="Duration of static clips in seconds")
    parser.add_argument("--tracked_duration", type=float, default=5.0, help="Duration of tracked clips in seconds")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for GPU inference")
    parser.add_argument("--workers", type=int, default=4, help="Number of CPU workers for parallel video extraction")
    parser.add_argument("--start_time", type=str, default=None, help="Start time in HH:MM:SS or MM:SS format")
    parser.add_argument("--end_time", type=str, default=None, help="End time in HH:MM:SS or MM:SS format")
    parser.add_argument("--max_total_duration", type=float, default=60.0, help="Stop saving clips once the tracked clips total this duration in seconds")
    parser.add_argument("--track_faces", action="store_true", help="Find and track faces instead of high-impact action")
    parser.add_argument("--prompts", type=str, default="anime sword fight, video game car crash, explosion, fast-paced action, intense combat", help="Comma-separated list of positive action prompts")
    parser.add_argument("--negative_prompt", type=str, default="a quiet scene, people talking, nothing happening, standing still, boring, menu screen", help="Comma-separated negative prompts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "static"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "tracked"), exist_ok=True)
    
    if args.track_faces:
        print("Face tracking mode enabled. Using OpenCV Haar Cascade to find subjects.")
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if face_cascade.empty():
            print("Error: Could not load Haar cascade.")
            return
    else:
        # 1. Setup Device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        print(f"Using device: {device}")
        
        # 2. Load Model
        print("Loading pre-trained X-CLIP zero-shot video classification model...")
        model_name = "microsoft/xclip-base-patch32"
        processor = XCLIPProcessor.from_pretrained(model_name)
        model = XCLIPModel.from_pretrained(model_name)
        model.eval()
        model.to(device)
        
        # Parse prompts
        positive_prompts = [p.strip() for p in args.prompts.split(',') if p.strip()]
        negative_prompts = [p.strip() for p in args.negative_prompt.split(',') if p.strip()]
        all_prompts = positive_prompts + negative_prompts
        print(f"Tracking {len(positive_prompts)} positive prompts and {len(negative_prompts)} negative prompts.")
    
    # 3. Read Video
    print(f"Analyzing video: {args.input_video}")
    cap = cv2.VideoCapture(args.input_video)
    if not cap.isOpened():
        print(f"Error: Could not open video {args.input_video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    print(f"Video duration: {duration:.2f}s, FPS: {fps}")
    
    start_time_sec = parse_time(args.start_time) if args.start_time else 0.0
    end_time_sec = parse_time(args.end_time) if args.end_time else duration
    end_time_sec = min(end_time_sec, duration)
    
    frames_per_clip = 16
    timestamps_scores = []
    current_time = start_time_sec
    
    print(f"Starting analysis pass from {start_time_sec:.2f}s to {end_time_sec:.2f}s...")
    
    batch_tensors = []
    batch_times = []
    
    # 4. Inference Loop
    while current_time < end_time_sec - (frames_per_clip / fps):
        cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
        frames = []
        for _ in range(frames_per_clip):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            
        if len(frames) == frames_per_clip:
            if args.track_faces:
                # Use Haar Cascade on the middle frame of the clip
                gray = cv2.cvtColor(frames[frames_per_clip // 2], cv2.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                if len(faces) > 0:
                    largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
                    face_area = largest_face[2] * largest_face[3]
                    # Score is face area; normalize roughly (say relative to 10% of 1080p screen)
                    # We just use area directly and a low threshold of 1000 for "any face"
                    if face_area > 1000:
                        print(f"  [!] Face detected at {current_time:.2f}s (Area: {face_area})")
                        timestamps_scores.append((current_time, face_area, "face"))
            else:
                # X-CLIP expects a list of frames (numpy arrays) for each video in the batch
                batch_tensors.append(frames)
                batch_times.append(current_time)
                
        if not args.track_faces:
            # Process the batch if it's full or if we're at the end of the window
            if len(batch_tensors) == args.batch_size or (current_time >= end_time_sec - (frames_per_clip / fps) and len(batch_tensors) > 0):
                # Prepare inputs for X-CLIP
                inputs = processor(
                    text=all_prompts,
                    videos=batch_tensors,
                    return_tensors="pt",
                    padding=True
                ).to(device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    # Get the text-video similarity probabilities
                    logits_per_video = outputs.logits_per_video
                    predictions = logits_per_video.softmax(dim=1)
                    
                for b_idx in range(len(batch_tensors)):
                    b_time = batch_times[b_idx]
                    b_pred = predictions[b_idx]
                    
                    # Sum the probabilities of all positive prompts (which are at the start of the list)
                    positive_probs = b_pred[:len(positive_prompts)]
                    action_score = positive_probs.sum().item()
                    
                    if action_score > args.threshold:
                        # Find the highest scoring positive prompt
                        top_idx = positive_probs.argmax().item()
                        top_class_name = positive_prompts[top_idx]
                        
                        print(f"  [!] '{top_class_name}' detected at {b_time:.2f}s (Confidence: {action_score:.3f})")
                        timestamps_scores.append((b_time, action_score, top_class_name))
    
                # Reset batch
                batch_tensors = []
                batch_times = []
            
        current_time += args.sample_interval
        
    cap.release()
    
    # 5. Peak Filtering (Non-Maximum Suppression)
    print("\nFiltering overlapping action scenes (Non-Maximum Suppression)...")
    timestamps_scores.sort(key=lambda x: x[1], reverse=True)
    
    clips_to_extract = []
    for t, score, top_class_name in timestamps_scores:
        overlap = False
        for ext_t, _, _ in clips_to_extract:
            if abs(t - ext_t) < args.gap:
                overlap = True
                break
        if not overlap:
            clips_to_extract.append((t, score, top_class_name))
            
    # Randomly sample if max_total_duration is set and we exceed it
    if args.max_total_duration > 0:
        max_clips = int(args.max_total_duration // args.tracked_duration)
        if len(clips_to_extract) > max_clips:
            print(f"Found {len(clips_to_extract)} action scenes, but max duration restricts us to {max_clips}. Randomly sampling...")
            clips_to_extract = random.sample(clips_to_extract, max_clips)
            
    clips_to_extract.sort(key=lambda x: x[0])
    print(f"Found {len(clips_to_extract)} distinct action scenes. Starting parallel extraction...")
    
    # 6. Parallel Extraction
    # Prepare jobs for the ProcessPoolExecutor
    extraction_jobs = []
    for i, (t, score, top_class_name) in enumerate(clips_to_extract):
        extraction_jobs.append((i, t, score, top_class_name, args.input_video, args.out_dir, args.static_duration, args.tracked_duration, args.track_faces))

    # Run OpenCV and ffmpeg extractions across multiple CPU cores
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        # executor.map runs them in parallel and waits for all to finish
        list(executor.map(process_extraction_job, extraction_jobs))
        
    print(f"\nDone! All clips (16:9 static and 9:16 tracked) saved to '{args.out_dir}/'")

if __name__ == "__main__":
    main()
