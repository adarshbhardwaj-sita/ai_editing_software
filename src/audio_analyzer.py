"""
Audio Analyzer Module
Detects interesting audio moments: volume spikes, energy changes, speech activity
"""

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d
from typing import List, Tuple


class AudioAnalyzer:
    def __init__(self, hop_length: int = 512, frame_length: int = 2048):
        self.hop_length = hop_length
        self.frame_length = frame_length
    
    def load_audio(self, video_path: str) -> Tuple[np.ndarray, int]:
        """Extract audio from video file"""
        # librosa can extract audio directly from video files
        audio, sr = librosa.load(video_path, sr=22050, mono=True)
        return audio, sr
    
    def compute_energy(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Compute RMS energy over time"""
        rms = librosa.feature.rms(
            y=audio, 
            frame_length=self.frame_length, 
            hop_length=self.hop_length
        )[0]
        return rms
    
    def compute_spectral_flux(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Compute spectral flux - detects sudden changes in audio spectrum"""
        # Get spectrogram
        spec = np.abs(librosa.stft(audio, hop_length=self.hop_length))
        
        # Compute flux (difference between consecutive frames)
        flux = np.zeros(spec.shape[1])
        flux[1:] = np.sum(np.maximum(0, spec[:, 1:] - spec[:, :-1]), axis=0)
        
        return flux
    
    def detect_onset_strength(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Detect onset strength - good for detecting beats, speech starts, etc."""
        onset_env = librosa.onset.onset_strength(
            y=audio, 
            sr=sr, 
            hop_length=self.hop_length
        )
        return onset_env
    
    def find_audio_peaks(
        self, 
        audio: np.ndarray, 
        sr: int, 
        threshold_percentile: float = 85,
        min_duration_sec: float = 2.0
    ) -> List[dict]:
        """
        Find interesting audio moments based on combined metrics.
        
        Returns list of dicts with:
        - start_time: start timestamp in seconds
        - end_time: end timestamp in seconds  
        - score: interest score (0-1)
        - type: 'audio'
        """
        # Compute features
        energy = self.compute_energy(audio, sr)
        flux = self.compute_spectral_flux(audio, sr)
        onset = self.detect_onset_strength(audio, sr)
        
        # Normalize all features to 0-1
        energy_norm = (energy - energy.min()) / (energy.max() - energy.min() + 1e-8)
        flux_norm = (flux - flux.min()) / (flux.max() - flux.min() + 1e-8)
        onset_norm = (onset - onset.min()) / (onset.max() - onset.min() + 1e-8)
        
        # Ensure all arrays are same length (take minimum)
        min_len = min(len(energy_norm), len(flux_norm), len(onset_norm))
        energy_norm = energy_norm[:min_len]
        flux_norm = flux_norm[:min_len]
        onset_norm = onset_norm[:min_len]
        
        # Combined score (weighted average)
        combined = 0.4 * energy_norm + 0.3 * flux_norm + 0.3 * onset_norm
        
        # Smooth the combined signal
        combined_smooth = uniform_filter1d(combined, size=10)
        
        # Find threshold
        threshold = np.percentile(combined_smooth, threshold_percentile)
        
        # Find regions above threshold
        above_threshold = combined_smooth > threshold
        
        # Convert frame indices to time
        frame_to_time = self.hop_length / sr
        
        # Find contiguous regions
        interesting_moments = []
        in_region = False
        region_start = 0
        
        for i, is_interesting in enumerate(above_threshold):
            if is_interesting and not in_region:
                # Start of interesting region
                in_region = True
                region_start = i
            elif not is_interesting and in_region:
                # End of interesting region
                in_region = False
                start_time = region_start * frame_to_time
                end_time = i * frame_to_time
                duration = end_time - start_time
                
                if duration >= min_duration_sec:
                    # Calculate average score for this region
                    avg_score = float(np.mean(combined_smooth[region_start:i]))
                    interesting_moments.append({
                        'start_time': round(start_time, 2),
                        'end_time': round(end_time, 2),
                        'duration': round(duration, 2),
                        'score': round(avg_score, 3),
                        'type': 'audio'
                    })
        
        # Handle case where video ends during interesting region
        if in_region:
            start_time = region_start * frame_to_time
            end_time = len(above_threshold) * frame_to_time
            duration = end_time - start_time
            
            if duration >= min_duration_sec:
                avg_score = float(np.mean(combined_smooth[region_start:]))
                interesting_moments.append({
                    'start_time': round(start_time, 2),
                    'end_time': round(end_time, 2),
                    'duration': round(duration, 2),
                    'score': round(avg_score, 3),
                    'type': 'audio'
                })
        
        return interesting_moments
    
    def analyze(
        self, 
        video_path: str, 
        threshold_percentile: float = 85,
        min_duration_sec: float = 2.0
    ) -> List[dict]:
        """
        Main entry point: analyze video and return interesting audio moments.
        """
        print("  Loading audio from video...")
        audio, sr = self.load_audio(video_path)
        
        print("  Analyzing audio features...")
        moments = self.find_audio_peaks(
            audio, sr, 
            threshold_percentile=threshold_percentile,
            min_duration_sec=min_duration_sec
        )
        
        print(f"  Found {len(moments)} interesting audio segments")
        return moments
