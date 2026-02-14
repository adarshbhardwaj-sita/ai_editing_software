"""
Visual Analyzer Module
Detects interesting visual moments: scene changes, high motion, faces, etc.
"""

import cv2
import numpy as np
from typing import List, Tuple
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm


class VisualAnalyzer:
    def __init__(self, sample_fps: float = 5.0):
        """
        Initialize visual analyzer.
        
        Args:
            sample_fps: Frames per second to sample (lower = faster processing)
        """
        self.sample_fps = sample_fps
    
    def compute_frame_difference(
        self, 
        frame1: np.ndarray, 
        frame2: np.ndarray
    ) -> float:
        """Compute difference between two frames"""
        # Convert to grayscale if needed
        if len(frame1.shape) == 3:
            frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        if len(frame2.shape) == 3:
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Compute absolute difference
        diff = cv2.absdiff(frame1, frame2)
        
        # Return mean difference as score
        return float(np.mean(diff))
    
    def compute_motion_score(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Compute optical flow-based motion score between frames"""
        # Convert to grayscale
        if len(frame1.shape) == 3:
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = frame1
            
        if len(frame2.shape) == 3:
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = frame2
        
        # Compute optical flow using Farneback method
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        # Compute magnitude of flow vectors
        magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        
        return float(np.mean(magnitude))
    
    def detect_scene_change(
        self, 
        frame1: np.ndarray, 
        frame2: np.ndarray, 
        threshold: float = 30.0
    ) -> bool:
        """Detect if there's a scene change between frames"""
        diff = self.compute_frame_difference(frame1, frame2)
        return diff > threshold
    
    def compute_visual_interest(self, frame: np.ndarray) -> float:
        """
        Compute visual interest score for a single frame.
        Based on: edge density, color variance, contrast
        """
        # Convert to grayscale for edge detection
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Edge density (Canny edges)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.mean(edges) / 255.0
        
        # Contrast (standard deviation)
        contrast = np.std(gray) / 128.0  # Normalize
        
        # Color variance (if color image)
        if len(frame.shape) == 3:
            color_var = np.mean([np.std(frame[:, :, i]) for i in range(3)]) / 128.0
        else:
            color_var = contrast
        
        # Combined score
        score = 0.4 * edge_density + 0.3 * contrast + 0.3 * color_var
        
        return float(score)
    
    def analyze_video(
        self, 
        video_path: str,
        threshold_percentile: float = 80,
        min_duration_sec: float = 2.0
    ) -> List[dict]:
        """
        Analyze video and find visually interesting moments.
        
        Returns list of dicts with:
        - start_time: start timestamp in seconds
        - end_time: end timestamp in seconds
        - score: interest score (0-1)
        - type: 'visual'
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        # Calculate frame skip for target sample fps
        frame_skip = max(1, int(fps / self.sample_fps))
        
        print(f"  Video: {duration:.1f}s, {fps:.1f} FPS, sampling every {frame_skip} frames")
        
        # Storage for analysis
        timestamps = []
        motion_scores = []
        interest_scores = []
        scene_changes = []
        
        prev_frame = None
        frame_idx = 0
        
        # Progress bar
        pbar = tqdm(total=total_frames // frame_skip, desc="  Analyzing frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_skip == 0:
                timestamp = frame_idx / fps
                timestamps.append(timestamp)
                
                # Resize for faster processing
                frame_small = cv2.resize(frame, (320, 180))
                
                # Compute visual interest of current frame
                interest = self.compute_visual_interest(frame_small)
                interest_scores.append(interest)
                
                # Compute motion and scene changes
                if prev_frame is not None:
                    motion = self.compute_motion_score(prev_frame, frame_small)
                    motion_scores.append(motion)
                    
                    is_scene_change = self.detect_scene_change(prev_frame, frame_small)
                    scene_changes.append(1.0 if is_scene_change else 0.0)
                else:
                    motion_scores.append(0.0)
                    scene_changes.append(0.0)
                
                prev_frame = frame_small.copy()
                pbar.update(1)
            
            frame_idx += 1
        
        pbar.close()
        cap.release()
        
        # Convert to numpy arrays
        timestamps = np.array(timestamps)
        motion_scores = np.array(motion_scores)
        interest_scores = np.array(interest_scores)
        scene_changes = np.array(scene_changes)
        
        # Normalize scores
        motion_norm = (motion_scores - motion_scores.min()) / (motion_scores.max() - motion_scores.min() + 1e-8)
        interest_norm = (interest_scores - interest_scores.min()) / (interest_scores.max() - interest_scores.min() + 1e-8)
        
        # Combined visual score
        # High motion + visual interest + near scene changes = interesting
        combined = 0.4 * motion_norm + 0.4 * interest_norm + 0.2 * scene_changes
        
        # Smooth the signal
        combined_smooth = uniform_filter1d(combined, size=5)
        
        # Find threshold
        threshold = np.percentile(combined_smooth, threshold_percentile)
        
        # Find regions above threshold
        above_threshold = combined_smooth > threshold
        
        # Find contiguous regions
        interesting_moments = []
        in_region = False
        region_start_idx = 0
        
        for i, is_interesting in enumerate(above_threshold):
            if is_interesting and not in_region:
                in_region = True
                region_start_idx = i
            elif not is_interesting and in_region:
                in_region = False
                start_time = timestamps[region_start_idx]
                end_time = timestamps[i]
                duration_sec = end_time - start_time
                
                if duration_sec >= min_duration_sec:
                    avg_score = float(np.mean(combined_smooth[region_start_idx:i]))
                    interesting_moments.append({
                        'start_time': round(start_time, 2),
                        'end_time': round(end_time, 2),
                        'duration': round(duration_sec, 2),
                        'score': round(avg_score, 3),
                        'type': 'visual'
                    })
        
        # Handle end of video
        if in_region:
            start_time = timestamps[region_start_idx]
            end_time = timestamps[-1]
            duration_sec = end_time - start_time
            
            if duration_sec >= min_duration_sec:
                avg_score = float(np.mean(combined_smooth[region_start_idx:]))
                interesting_moments.append({
                    'start_time': round(start_time, 2),
                    'end_time': round(end_time, 2),
                    'duration': round(duration_sec, 2),
                    'score': round(avg_score, 3),
                    'type': 'visual'
                })
        
        print(f"  Found {len(interesting_moments)} visually interesting segments")
        return interesting_moments
    
    def analyze(
        self, 
        video_path: str,
        threshold_percentile: float = 80,
        min_duration_sec: float = 2.0
    ) -> List[dict]:
        """Main entry point for visual analysis"""
        return self.analyze_video(
            video_path,
            threshold_percentile=threshold_percentile,
            min_duration_sec=min_duration_sec
        )
