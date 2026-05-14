"""Entropy calculator for document analysis."""

import re
from collections import Counter
from typing import Dict
import numpy as np


class EntropyCalculator:
    """
    Calculate entropy metrics for text to determine chunking strategy.
    
    Entropy measures:
    - Information density (Shannon entropy)
    - Topic shifts (semantic variance)
    - Structural variance
    """
    
    def __init__(self):
        """Initialize entropy calculator."""
        pass
    
    def calculate_shannon_entropy(self, text: str) -> float:
        """
        Calculate Shannon entropy of text (information density).
        
        Higher entropy = more diverse vocabulary = more complex content.
        
        Args:
            text: Input text
            
        Returns:
            Shannon entropy score (0.0 to ~10.0)
        """
        if not text or len(text.strip()) == 0:
            return 0.0
        
        # Tokenize into words
        words = re.findall(r'\b\w+\b', text.lower())
        
        if not words:
            return 0.0
        
        # Calculate word frequencies
        word_counts = Counter(words)
        total_words = len(words)
        
        # Calculate Shannon entropy: H = -Σ(p(x) * log2(p(x)))
        entropy = 0.0
        for count in word_counts.values():
            probability = count / total_words
            entropy -= probability * np.log2(probability)
        
        return entropy
    
    def calculate_topic_shift_entropy(self, text: str) -> float:
        """
        Calculate topic shift entropy (how often topics change).
        
        Measures variance in sentence lengths and vocabulary diversity
        across sections.
        
        Args:
            text: Input text
            
        Returns:
            Topic shift score (0.0 to 1.0)
        """
        if not text or len(text.strip()) == 0:
            return 0.0
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 2:
            return 0.0
        
        # Calculate sentence length variance
        sentence_lengths = [len(s.split()) for s in sentences]
        length_variance = np.var(sentence_lengths) if sentence_lengths else 0.0
        
        # Normalize to 0-1 range (higher variance = more topic shifts)
        normalized_variance = min(1.0, length_variance / 100.0)
        
        return normalized_variance
    
    def calculate_structural_variance(self, text: str) -> float:
        """
        Calculate structural variance (formatting, lists, tables).
        
        Higher variance = more structured content.
        
        Args:
            text: Input text
            
        Returns:
            Structural variance score (0.0 to 1.0)
        """
        if not text or len(text.strip()) == 0:
            return 0.0
        
        # Count structural elements
        newlines = text.count('\n')
        tabs = text.count('\t')
        bullets = len(re.findall(r'^\s*[-*•]\s', text, re.MULTILINE))
        numbers = len(re.findall(r'^\s*\d+[.)]\s', text, re.MULTILINE))
        tables = text.count('|')
        
        # Calculate structural density
        text_length = len(text)
        structural_density = (newlines + tabs + bullets + numbers + tables) / max(text_length, 1)
        
        # Normalize to 0-1 range
        normalized_density = min(1.0, structural_density * 100)
        
        return normalized_density
    
    def calculate_combined_entropy(self, text: str) -> float:
        """
        Calculate combined entropy score.
        
        Combines Shannon entropy, topic shifts, and structural variance
        into a single metric.
        
        Args:
            text: Input text
            
        Returns:
            Combined entropy score (0.0 to 1.0)
        """
        shannon = self.calculate_shannon_entropy(text)
        topic_shift = self.calculate_topic_shift_entropy(text)
        structural = self.calculate_structural_variance(text)
        
        # Normalize Shannon entropy (typical range 0-10)
        normalized_shannon = min(1.0, shannon / 10.0)
        
        # Weighted combination
        # Shannon (50%) + Topic Shift (30%) + Structural (20%)
        combined = (
            0.5 * normalized_shannon +
            0.3 * topic_shift +
            0.2 * structural
        )
        
        return combined
    
    def classify_entropy_level(self, entropy: float) -> str:
        """
        Classify entropy into low/medium/high categories.
        
        Args:
            entropy: Combined entropy score (0.0 to 1.0)
            
        Returns:
            Entropy level: "low", "medium", or "high"
        """
        if entropy < 0.3:
            return "low"
        elif entropy < 0.6:
            return "medium"
        else:
            return "high"
    
    def get_entropy_metrics(self, text: str) -> Dict[str, float]:
        """
        Get all entropy metrics for analysis.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entropy metrics
        """
        return {
            "shannon_entropy": self.calculate_shannon_entropy(text),
            "topic_shift_entropy": self.calculate_topic_shift_entropy(text),
            "structural_variance": self.calculate_structural_variance(text),
            "combined_entropy": self.calculate_combined_entropy(text),
            "entropy_level": self.classify_entropy_level(
                self.calculate_combined_entropy(text)
            ),
        }
