"""
AI Video Highlight Detector
Analyzes a video to find interesting moments based on audio and visual cues.

Usage:
    python main.py <video_path> [options]
    
Example:
    python main.py my_video.mp4
    python main.py my_video.mp4 --max-highlights 10 --min-duration 5
"""

import argparse
import sys
import os
import json
from pathlib import Path

from src.highlight_detector import HighlightDetector


def main():
    parser = argparse.ArgumentParser(
        description='Detect interesting moments in a video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py video.mp4
  python main.py video.mp4 --max-highlights 5
  python main.py video.mp4 --threshold 70 --min-duration 5
  python main.py video.mp4 --output highlights.json
        """
    )
    
    parser.add_argument(
        'video_path',
        type=str,
        help='Path to the input video file'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=75,
        help='Interest threshold percentile (0-100, default: 75). Lower = more highlights'
    )
    
    parser.add_argument(
        '--min-duration',
        type=float,
        default=3.0,
        help='Minimum duration in seconds for a highlight (default: 3.0)'
    )
    
    parser.add_argument(
        '--max-highlights',
        type=int,
        default=None,
        help='Maximum number of highlights to return (default: all)'
    )
    
    parser.add_argument(
        '--audio-weight',
        type=float,
        default=0.5,
        help='Weight for audio analysis (0-1, default: 0.5)'
    )
    
    parser.add_argument(
        '--visual-weight',
        type=float,
        default=0.5,
        help='Weight for visual analysis (0-1, default: 0.5)'
    )
    
    parser.add_argument(
        '--sample-fps',
        type=float,
        default=5.0,
        help='Frames per second to sample for visual analysis (default: 5.0)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output JSON file path (optional)'
    )
    
    parser.add_argument(
        '--merge-gap',
        type=float,
        default=2.0,
        help='Gap threshold in seconds for merging nearby segments (default: 2.0)'
    )
    
    args = parser.parse_args()
    
    # Validate video path
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        sys.exit(1)
    
    # Print header
    print("\n" + "="*60)
    print("  AI VIDEO HIGHLIGHT DETECTOR")
    print("="*60)
    print(f"\nAnalyzing: {args.video_path}")
    print(f"Settings:")
    print(f"  - Threshold: {args.threshold}%")
    print(f"  - Min duration: {args.min_duration}s")
    print(f"  - Max highlights: {args.max_highlights or 'unlimited'}")
    print(f"  - Audio weight: {args.audio_weight}")
    print(f"  - Visual weight: {args.visual_weight}")
    
    # Create detector and analyze
    detector = HighlightDetector(
        audio_weight=args.audio_weight,
        visual_weight=args.visual_weight,
        sample_fps=args.sample_fps
    )
    
    try:
        highlights = detector.detect_highlights(
            video_path=args.video_path,
            threshold_percentile=args.threshold,
            min_duration_sec=args.min_duration,
            max_highlights=args.max_highlights,
            merge_gap=args.merge_gap
        )
        
        # Print results
        detector.print_highlights(highlights)
        
        # Save to JSON if requested
        if args.output:
            output_path = Path(args.output)
            with open(output_path, 'w') as f:
                json.dump({
                    'video': args.video_path,
                    'settings': {
                        'threshold': args.threshold,
                        'min_duration': args.min_duration,
                        'audio_weight': args.audio_weight,
                        'visual_weight': args.visual_weight
                    },
                    'highlights': highlights
                }, f, indent=2)
            print(f"\nResults saved to: {output_path}")
        
        # Summary
        if highlights:
            total_duration = sum(h['duration'] for h in highlights)
            print(f"\nSummary:")
            print(f"  Total highlights: {len(highlights)}")
            print(f"  Total interesting time: {total_duration:.1f}s")
            print(f"  Average segment duration: {total_duration/len(highlights):.1f}s")
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
