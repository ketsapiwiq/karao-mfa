#!/usr/bin/env python3
"""
Grapheme-to-Phoneme Alignment Extractor for MFA G2P Model

This module extracts letter-level (grapheme) to phoneme alignments from the 
Montreal Forced Aligner's G2P model. This enables creating Enhanced LRC files
with karaoke-style letter-level timestamps.

Usage:
    from g2p_aligner import G2PAligner
    
    aligner = G2PAligner('/path/to/g2p/model')
    alignment = aligner.get_alignment('rachida')
    # [('r', 'ʁ'), ('a', 'ʁ'), ('c', 'ʃ'), ('h', 'ʃ'), ('i', 'i'), ('d', 'd'), ('a', 'd')]
"""

import pynini
import pywrapfst
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class LetterTimestamp:
    """A letter with its start and end timestamps"""
    letter: str
    phoneme: str
    start: float
    end: float
    
    def __repr__(self):
        return f"'{self.letter}'({self.phoneme}) [{self.start:.3f}-{self.end:.3f}]"


class G2PAligner:
    """
    Grapheme-to-Phoneme aligner using MFA's G2P model.
    
    Extracts letter-level alignments from the phonetisaurus FST model,
    allowing conversion of phoneme-level timestamps to letter-level timestamps.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the G2P aligner.
        
        Args:
            model_path: Path to the MFA G2P model directory (e.g., french_mfa)
        """
        self.model_path = Path(model_path)
        self._load_model()
    
    def _load_model(self):
        """Load the G2P model files"""
        self.fst = pynini.Fst.read(str(self.model_path / 'model.fst'))
        self.grapheme_table = pywrapfst.SymbolTable.read_text(
            str(self.model_path / 'graphemes.sym')
        )
        self.phone_table = pywrapfst.SymbolTable.read_text(
            str(self.model_path / 'phones.sym')
        )
        
        with open(self.model_path / 'meta.json') as f:
            self.meta = json.load(f)
        
        self.grapheme_order = self.meta['grapheme_order']
        self.sequence_separator = self.meta['sequence_separator']
        self.graphemes = set(self.meta['graphemes'])
    
    def _create_word_fst(self, word: str) -> pynini.Fst:
        """
        Create a word FST using the Phonetisaurus approach.
        
        This creates an FST where arcs have grapheme sequences as both
        input and output labels.
        """
        word_chars = [c for c in word if c in self.graphemes]
        
        fst_w = pynini.Fst()
        one = pywrapfst.Weight.one(fst_w.weight_type())
        max_state = 0
        
        for i in range(len(word_chars)):
            start_state = fst_w.add_state()
            for j in range(1, self.grapheme_order + 1):
                if i + j <= len(word_chars):
                    substring = self.sequence_separator.join(word_chars[i : i + j])
                    ilabel = self.grapheme_table.find(substring)
                    if ilabel != pywrapfst.NO_LABEL:
                        fst_w.add_arc(start_state, pynini.Arc(ilabel, ilabel, one, i + j))
                        if i + j >= max_state:
                            max_state = i + j
        
        for _ in range(fst_w.num_states(), max_state + 1):
            fst_w.add_state()
        
        fst_w.set_start(0)
        fst_w.set_final(len(word_chars), one)
        fst_w.set_input_symbols(self.grapheme_table)
        fst_w.set_output_symbols(self.grapheme_table)
        
        return fst_w
    
    def get_alignment(self, word: str) -> List[Tuple[str, str]]:
        """
        Get grapheme-to-phoneme alignment for a word.
        
        Args:
            word: The word to align (e.g., 'rachida')
            
        Returns:
            List of (grapheme_sequence, phoneme) tuples
            E.g., [('r|a', 'ʁ'), ('c|h', 'ʃ'), ('i', 'i'), ('d|a', 'd')]
        """
        word_fst = self._create_word_fst(word)
        
        # Set up model with symbol tables
        model = pynini.Fst.read(str(self.model_path / 'model.fst'))
        model.set_input_symbols(self.grapheme_table)
        model.set_output_symbols(self.phone_table)
        
        # Compose and get shortest path
        composed = pynini.compose(word_fst, model)
        shortest = pynini.shortestpath(composed)
        
        # Walk through from start state to get alignment
        alignments = []
        current_state = shortest.start()
        
        while current_state is not None:
            arcs = list(shortest.arcs(current_state))
            if not arcs:
                break
            
            arc = arcs[0]
            if arc.ilabel != 0 and arc.olabel != 0:
                grapheme = self.grapheme_table.find(arc.ilabel)
                phone = self.phone_table.find(arc.olabel)
                alignments.append((grapheme, phone))
            
            current_state = arc.nextstate if arc.nextstate != current_state else None
        
        return alignments
    
    def expand_alignment(self, alignments: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Expand grapheme sequences to individual letters.
        
        Args:
            alignments: List of (grapheme_sequence, phoneme) tuples
            
        Returns:
            List of (letter, phoneme) tuples
            E.g., [('r', 'ʁ'), ('a', 'ʁ'), ('c', 'ʃ'), ('h', 'ʃ'), ...]
        """
        expanded = []
        for grapheme_seq, phone in alignments:
            letters = grapheme_seq.split(self.sequence_separator)
            for letter in letters:
                if letter:
                    expanded.append((letter, phone))
        return expanded
    
    def get_phonemes(self, word: str) -> str:
        """
        Get the phoneme sequence for a word.
        
        Args:
            word: The word to get phonemes for
            
        Returns:
            Space-separated phoneme string (e.g., 'ʁ a ʃ i d a')
        """
        alignments = self.get_alignment(word)
        # Get unique phonemes in order (skipping duplicates from expansion)
        phonemes = []
        seen = set()
        for grapheme_seq, phone in alignments:
            letters = grapheme_seq.split(self.sequence_separator)
            for letter in letters:
                if letter and letter not in seen:
                    seen.add(letter)
                    phonemes.append(phone)
                    break  # Only add one phoneme per grapheme group
        return ' '.join(phonemes)
    
    def get_letter_phonemes(self, word: str) -> List[Tuple[str, str]]:
        """
        Get letter-to-phoneme mapping for a word.
        
        Args:
            word: The word to map
            
        Returns:
            List of (letter, phoneme) tuples
        """
        alignments = self.get_alignment(word)
        return self.expand_alignment(alignments)


def align_word_to_timestamps(
    word: str,
    phoneme_timestamps: List[Tuple[str, float, float]],
    aligner: G2PAligner
) -> List[LetterTimestamp]:
    """
    Align a word's letters to phoneme timestamps.
    
    Args:
        word: The word to align (e.g., 'rachida')
        phoneme_timestamps: List of (phoneme, start, end) tuples
        aligner: G2PAligner instance
        
    Returns:
        List of LetterTimestamp objects
    """
    # Get letter->phoneme mapping
    letter_phonemes = aligner.get_letter_phonemes(word)
    
    if not letter_phonemes:
        return []
    
    # Build phoneme lookup
    phoneme_lookup = {}
    for phoneme, start, end in phoneme_timestamps:
        if phoneme not in phoneme_lookup:
            phoneme_lookup[phoneme] = []
        phoneme_lookup[phoneme].append((start, end))
    
    # Map letters to timestamps
    result = []
    for letter, expected_phoneme in letter_phonemes:
        # Find the first unused timestamp for this phoneme
        if expected_phoneme in phoneme_lookup and phoneme_lookup[expected_phoneme]:
            start, end = phoneme_lookup[expected_phoneme].pop(0)
            result.append(LetterTimestamp(
                letter=letter,
                phoneme=expected_phoneme,
                start=start,
                end=end
            ))
        else:
            # Fallback: use previous end time or 0
            prev_end = result[-1].end if result else 0
            result.append(LetterTimestamp(
                letter=letter,
                phoneme=expected_phoneme,
                start=prev_end,
                end=prev_end + 0.1  # Default 100ms duration
            ))
    
    return result


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python g2p_aligner.py <model_path> [word]")
        print("Example: python g2p_aligner.py /mfa/pretrained_models/g2p/french_mfa rachida")
        sys.exit(1)
    
    model_path = sys.argv[1]
    aligner = G2PAligner(model_path)
    
    if len(sys.argv) > 2:
        word = sys.argv[2]
        alignments = aligner.get_alignment(word)
        expanded = aligner.expand_alignment(alignments)
        print(f"Word: {word}")
        print(f"Alignment: {alignments}")
        print(f"Expanded: {expanded}")
    else:
        # Test with multiple words
        test_words = ['rachida', 'bonjour', 'vous', 'jean', 'chat', 'merci', 'oui']
        for word in test_words:
            alignments = aligner.get_alignment(word)
            expanded = aligner.expand_alignment(alignments)
            print(f"{word}: {expanded}")
