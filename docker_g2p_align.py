#!/usr/bin/env python3
"""
Docker-based G2P alignment helper.
Runs inside Docker to perform G2P alignment using pynini.
"""

import sys
import json
from pathlib import Path

from g2p_aligner import G2PAligner


def main():
    if len(sys.argv) < 3:
        print("Usage: docker_g2p_align.py <model_path> <words_file> [output_file]")
        print("  words_file: JSON file with list of words to align")
        print("  output_file: JSON file to write alignments (default: stdout)")
        sys.exit(1)
    
    model_path = sys.argv[1]
    words_file = sys.argv[2]
    output_file = sys.argv[3] if len(sys.argv) > 3 else None
    
    with open(words_file, 'r', encoding='utf-8') as f:
        words = json.load(f)
    
    aligner = G2PAligner(model_path)
    
    alignments = {}
    for word in words:
        try:
            letter_phonemes = aligner.get_letter_phonemes(word)
            alignments[word] = letter_phonemes
        except Exception as e:
            print(f"Warning: Failed to align '{word}': {e}", file=sys.stderr)
            alignments[word] = []
    
    output_json = json.dumps(alignments, ensure_ascii=False, indent=2)
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_json)
    else:
        print(output_json)


if __name__ == '__main__':
    main()