"""
Highlight Detector
Combines audio and visual analysis to find the most interesting moments in a video.
"""

from typing import List, Optional
from .audio_analyzer import AudioAnalyzer
from .visual_analyzer import VisualAnalyzer


class HighlightDetector:
    def __init__(
        self, 
        audio_weight: float = 0.5, 
        visual_weight: float = 0.5,
        sample_fps: float = 5.0
    ):
        """
        Initialize highlight detector.
        
        Args:
            audio_weight: Weight for audio-based interest (0-1)
            visual_weight: Weight for visual-based interest (0-1)
            sample_fps: Frames per second to sample for visual analysis
        """
        self.audio_weight = audio_weight
        self.visual_weight = visual_weight
        self.audio_analyzer = AudioAnalyzer()
        self.visual_analyzer = VisualAnalyzer(sample_fps=sample_fps)
    
    def merge_overlapping_segments(
        self, 
        segments: List[dict], 
        gap_threshold: float = 1.0
    ) -> List[dict]:
        """
        Merge segments that overlap or are close together.
        
        Args:
            segments: List of segment dicts
            gap_threshold: Maximum gap (seconds) between segments to merge
        """
        if not segments:
            return []
        
        # Sort by start time
        sorted_segments = sorted(segments, key=lambda x: x['start_time'])
        
        merged = []
        current = sorted_segments[0].copy()
        
        for segment in sorted_segments[1:]:
            # Check if segments overlap or are close
            if segment['start_time'] <= current['end_time'] + gap_threshold:
                # Merge: extend end time and combine scores
                current['end_time'] = max(current['end_time'], segment['end_time'])
                current['duration'] = round(current['end_time'] - current['start_time'], 2)
                # Average the scores
                current['score'] = round((current['score'] + segment['score']) / 2, 3)
                # Combine types
                types = set(current.get('types', [current['type']]))
                types.add(segment['type'])
                current['types'] = list(types)
                current['type'] = 'combined' if len(types) > 1 else list(types)[0]
            else:
                # No overlap, save current and start new
                merged.append(current)
                current = segment.copy()
        
        # Don't forget the last segment
        merged.append(current)
        
        return merged
    
    def detect_highlights(
        self,
        video_path: str,
        threshold_percentile: float = 80,
        min_duration_sec: float = 3.0,
        max_highlights: Optional[int] = None,
        merge_gap: float = 2.0
    ) -> List[dict]:
        """
        Detect interesting moments in a video using both audio and visual analysis.
        
        Args:
            video_path: Path to video file
            threshold_percentile: Percentile threshold for "interesting" (0-100)
            min_duration_sec: Minimum duration for a highlight segment
            max_highlights: Maximum number of highlights to return (None = all)
            merge_gap: Gap threshold for merging nearby segments
            
        Returns:
            List of highlight segments, sorted by score (most interesting first)
        """
        all_segments = []
        
        # Audio analysis
        if self.audio_weight > 0:
            print("\n[1/2] Analyzing audio...")
            try:
                audio_segments = self.audio_analyzer.analyze(
                    video_path,
                    threshold_percentile=threshold_percentile,
                    min_duration_sec=min_duration_sec
                )
                # Apply weight to scores
                for seg in audio_segments:
                    seg['score'] *= self.audio_weight
                all_segments.extend(audio_segments)
            except Exception as e:
                print(f"  Warning: Audio analysis failed: {e}")
        
        # Visual analysis
        if self.visual_weight > 0:
            print("\n[2/2] Analyzing visuals...")
            try:
                visual_segments = self.visual_analyzer.analyze(
                    video_path,
                    threshold_percentile=threshold_percentile,
                    min_duration_sec=min_duration_sec
                )
                # Apply weight to scores
                for seg in visual_segments:
                    seg['score'] *= self.visual_weight
                all_segments.extend(visual_segments)
            except Exception as e:
                print(f"  Warning: Visual analysis failed: {e}")
        
        # Merge overlapping segments
        print("\nMerging overlapping segments...")
        merged_segments = self.merge_overlapping_segments(all_segments, gap_threshold=merge_gap)
        
        # Sort by score (most interesting first)
        merged_segments.sort(key=lambda x: x['score'], reverse=True)
        
        # Limit number of highlights if specified
        if max_highlights is not None and len(merged_segments) > max_highlights:
            merged_segments = merged_segments[:max_highlights]
        
        # Re-sort by time for final output
        merged_segments.sort(key=lambda x: x['start_time'])
        
        return merged_segments
    
    def format_timestamp(self, seconds: float) -> str:
        """Convert seconds to MM:SS format"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def print_highlights(self, highlights: List[dict]) -> None:
        """Pretty print the highlights"""
        if not highlights:
            print("\nNo interesting moments found.")
            return
        
        print(f"\n{'='*60}")
        print(f"FOUND {len(highlights)} INTERESTING MOMENTS")
        print(f"{'='*60}\n")
        
        for i, h in enumerate(highlights, 1):
            start = self.format_timestamp(h['start_time'])
            end = self.format_timestamp(h['end_time'])
            score_bar = '█' * int(h['score'] * 20) + '░' * (20 - int(h['score'] * 20))
            
            highlight_type = h.get('types', [h['type']])
            if isinstance(highlight_type, list):
                type_str = ' + '.join(highlight_type)
            else:
                type_str = highlight_type
            
            print(f"  #{i}  {start} → {end}  ({h['duration']}s)")
            print(f"      Score: [{score_bar}] {h['score']:.2f}")
            print(f"      Type:  {type_str}")
            print()
