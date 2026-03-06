#!/usr/bin/env python3
"""
Simple LRC Word-Level Timestamp Aligner using Whisper.

Uses Whisper with word_timestamps=True to get word-level timestamps.

Usage:
    python lrc_word_align_v2.py audio.mp3 --output enhanced.lrc
"""

import argparse
import os
import sys


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds to LRC timestamp [mm:ss.xx]."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    centis = int((seconds % 1) * 100)
    return f"[{minutes:02d}:{secs:02d}.{centis:02d}]"


def transcribe_with_word_timestamps(audio_path: str, language: str = 'fr'):
    """Use Whisper to get word-level timestamps."""
    import whisper
    
    print("Loading Whisper model...")
    model = whisper.load_model("small")
    
    print(f"Transcribing {audio_path}...")
    result = model.transcribe(audio_path, language=language, word_timestamps=True)
    
    return result


def generate_enhanced_lrc(result: dict, output_path: str) -> str:
    """Generate enhanced LRC with word-level timestamps from Whisper result."""
    lines = []
    
    for segment in result.get("segments", []):
        words = segment.get("words", [])
        if not words:
            continue
        
        line_parts = []
        for word_data in words:
            word_text = word_data.get("word", word_data.get("text", "")).strip()
            start = word_data.get("start", 0)
            if word_text:
                line_parts.append(format_lrc_timestamp(start) + word_text)
        
        if line_parts:
            lines.append(' '.join(line_parts))
    
    output = '\n'.join(lines)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(output)
    
    return output


def main():
    parser = argparse.ArgumentParser(
        description='Generate word-level timestamps using Whisper'
    )
    parser.add_argument('audio', help='Path to audio file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('-l', '--language', default='fr', help='Language code (default: fr)')
    
    args = parser.parse_args()
    
    if args.output is None:
        base = os.path.splitext(args.audio)[0]
        args.output = f"{base}_word_timestamps.lrc"
    
    result = transcribe_with_word_timestamps(args.audio, args.language)
    
    print("Generating enhanced LRC...")
    output = generate_enhanced_lrc(result, args.output)
    
    print(f"Output written to: {args.output}")
    print(f"\nTotal words: {sum(len(seg.get('words', [])) for seg in result.get('segments', []))}")


if __name__ == '__main__':
    main()
