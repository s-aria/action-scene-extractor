# Action Scene Extractor

An intelligent, AI-powered command-line tool that analyzes video files (live-action, anime, or video games), detects high-impact action scenes or faces, and automatically extracts them into cinematic 9:16 vertical clips perfect for Shorts, TikTok, or Reels.

## Features

- **Zero-Shot Action Detection:** Powered by Hugging Face's `X-CLIP` Vision-Language Model. You don't just search for predefined actions; you describe what you want to see (e.g., "anime sword fight" or "car chase") and the AI finds it.
- **Smart Auto-Framing:** Uses OpenCV motion tracking to find the center of action and applies a buttery-smooth Gaussian camera pan to crop the 16:9 video into a dynamic 9:16 vertical format without losing the subject.
- **Face Tracking Mode:** Bypass the heavy AI models and use lightning-fast OpenCV Haar Cascades to hunt for close-ups and track faces perfectly across the screen.
- **Hardware Accelerated:** Fully optimized for Apple Silicon (M-series chips) using Metal Performance Shaders (MPS) for GPU-accelerated inference.
- **Parallel Processing:** Extracts and crops multiple clips simultaneously using multi-core CPU processing.
- **Smart Sampling:** Give it a maximum duration (e.g., 60 seconds), and the script will randomly sample the best action clips from across the *entire* movie to ensure a diverse output.

## Prerequisites

### 1. System Dependencies
Ensure you have `ffmpeg` installed on your system:
```bash
brew install ffmpeg
```

### 2. Python Dependencies
It is highly recommended to use a Python virtual environment (`venv`).

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install the required ML and video processing libraries
pip install opencv-python torch torchvision numpy transformers Pillow
```

## Usage

Run the script from the command line, pointing it to your video file.

### Basic Run (Live-Action Movies)
Uses the default prompts to find explosions, fights, and fast-paced action.
```bash
python3 action_extractor.py path/to/movie.mp4
```

### Video Games & Anime (Custom Prompts)
Tell the AI exactly what art style or action you are looking for using `--prompts` and what to ignore using `--negative_prompt`.
```bash
python3 action_extractor.py path/to/anime_or_game.mp4 \
    --prompts "intense anime sword fight, fast motion animation, chaotic gameplay explosion" \
    --negative_prompt "a quiet scene, standing still, boring menu screen"
```

### Face Tracking Mode
Ignore action and just find the best character close-ups.
```bash
python3 action_extractor.py path/to/video.mp4 --track_faces
```

### Advanced Configuration (Time Windows & Limits)
Only scan the middle of the movie and extract a randomized 60 seconds of footage.
```bash
python3 action_extractor.py path/to/movie.mp4 \
    --start_time 1:00:00 \
    --end_time 1:30:00 \
    --max_total_duration 60 \
    --static_duration 3.0 \
    --tracked_duration 5.0
```

## Outputs
For every detected scene, the script outputs two audio-free vertical videos into your `--out_dir` (default: `action_clips/`):
1. **Static (`static/`):** A perfectly center-cropped 9:16 video.
2. **Tracked (`tracked/`):** A 9:16 video where the camera dynamically pans to follow the motion or face.