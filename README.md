# AI Video Highlight Detector

Automatically detect interesting moments in videos using AI-powered audio and visual analysis.

## Features

- **Audio Analysis**: Detects volume spikes, spectral changes, and onset patterns (speech starts, beats, etc.)
- **Visual Analysis**: Detects scene changes, high motion, and visually interesting frames
- **Smart Merging**: Combines overlapping segments and scores them by interest level
- **Configurable**: Adjust thresholds, weights, and duration requirements

## Installation

1. Make sure you have Python 3.8+ installed
2. Install FFmpeg (required for video processing):
   - Windows: `winget install FFmpeg` or download from https://ffmpeg.org
   - Mac: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage
```bash
python main.py your_video.mp4
```

### With Options
```bash
# Find top 5 most interesting moments
python main.py video.mp4 --max-highlights 5

# Lower threshold = more highlights detected
python main.py video.mp4 --threshold 60

# Require longer segments (minimum 10 seconds)
python main.py video.mp4 --min-duration 10

# Focus more on audio than visuals
python main.py video.mp4 --audio-weight 0.7 --visual-weight 0.3

# Save results to JSON file
python main.py video.mp4 --output results.json
```

### All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--threshold` | 75 | Interest threshold percentile (0-100). Lower = more highlights |
| `--min-duration` | 3.0 | Minimum duration in seconds for a highlight |
| `--max-highlights` | None | Maximum number of highlights to return |
| `--audio-weight` | 0.5 | Weight for audio analysis (0-1) |
| `--visual-weight` | 0.5 | Weight for visual analysis (0-1) |
| `--sample-fps` | 5.0 | Frames per second to sample for visual analysis |
| `--merge-gap` | 2.0 | Gap threshold for merging nearby segments |
| `--output` | None | Output JSON file path |

## Output

The tool outputs a list of interesting moments with:
- **Start/End Time**: When the interesting segment starts and ends
- **Duration**: Length of the segment
- **Score**: Interest score (0-1, higher = more interesting)
- **Type**: Whether it was detected via audio, visual, or both

Example output:
```
============================================================
FOUND 3 INTERESTING MOMENTS
============================================================

  #1  00:45 → 01:12  (27.0s)
      Score: [████████████████░░░░] 0.82
      Type:  audio + visual

  #2  02:30 → 02:48  (18.0s)
      Score: [██████████████░░░░░░] 0.71
      Type:  visual

  #3  04:15 → 04:35  (20.0s)
      Score: [████████████░░░░░░░░] 0.65
      Type:  audio
```

## How It Works

### Audio Analysis
1. Extracts audio from video
2. Computes RMS energy (volume levels)
3. Computes spectral flux (sudden sound changes)
4. Detects onset strength (beats, speech starts)
5. Combines metrics to find high-energy audio moments

### Visual Analysis
1. Samples frames at configured FPS
2. Computes motion between frames (optical flow)
3. Detects scene changes (large frame differences)
4. Analyzes visual interest (edges, contrast, color variance)
5. Combines metrics to find visually interesting moments

### Merging
- Overlapping or nearby segments are merged
- Final score is averaged from combined detections
- Results sorted by timestamp for easy reference

## Next Steps (Coming Soon)

- [ ] Automatic clip extraction
- [ ] Zoom/pan effects
- [ ] Caption generation
- [ ] Batch processing
- [ ] Web interface
