#!/usr/bin/env python3
"""
Simple LRC Word-Level Timestamp Aligner using Whisper.

This version uses OpenAI Whisper with word_timestamps=True to get
word-level timestamps directly, without requiring MFA.

Usage:
    python lrc_word_align_simple.py audio.mp3 lyrics.lrc --output enhanced.lrc
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


def parse_lrc_timestamp(ts_str: str) -> float:
    """Parse LRC timestamp [mm:ss.xx] to seconds."""
    ts_str = ts_str.strip('[]')
    match = re.match(r'(\d+):(\d+)[.:](\d+)', ts_str)
    if match:
        minutes, seconds, centis = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if len(match.group(3)) == 2:
            return minutes * 60 + seconds + centis / 100.0
        else:
            return minutes * 60 + seconds + centis / 1000.0
    match = re.match(r'(\d+):(\d+)', ts_str)
    if match:
        minutes, seconds = int(match.group(1)), int(match.group(2))
        return minutes * 60 + seconds
    raise ValueError(f"Invalid LRC timestamp: {ts_str}")


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds to LRC timestamp [mm:ss.xx]."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    centis = int((seconds % 1) * 100)
    return f"[{minutes:02d}:{secs:02d}.{centis:02d}]"


def parse_lrc(lrc_path: str) -> List[tuple]:
    """Parse LRC file into list of (timestamp, text) tuples."""
    lines = []
    with open(lrc_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    for line in content.split('\n'):
        line = line.strip()
        if not line:
            continue
        
        if line.startswith('[') and ']' in line:
            bracket_end = line.index(']')
            inner = line[1:bracket_end]
            if ':' in inner:
                ts_pattern = re.match(r'^\d+:\d+(?:[.:]\d+)?$', inner)
                if not ts_pattern:
                    continue
        
        ts_match = re.match(r'\[(\d+:\d+(?:[.:]\d+)?)\](.*)', line)
        if ts_match:
            timestamp = parse_lrc_timestamp(f"[{ts_match.group(1)}]")
            text = ts_match.group(2).strip()
            if text:
                lines.append((timestamp, text))
        elif line and not line.startswith('['):
            lines.append((None, line))
    
    return lines


def get_word_timestamps_whisper(audio_path: str, language: str = 'fr') -> List[WordTimestamp]:
    """Use Whisper to get word-level timestamps."""
    import whisper
    
    print("Loading Whisper model...")
    model = whisper.load_model("small")
    
    print(f"Transcribing {audio_path}...")
    result = model.transcribe(audio_path, language=language, word_timestamps=True)
    
    words = []
    for segment in result.get("segments", []):
        for word_data in segment.get("words", []):
            words.append(WordTimestamp(
                word=word_data.get("word", word_data.get("text", "")).strip(),
                start=word_data.get("start", 0),
                end=word_data.get("end", 0)
            ))
    
    print(f"Found {len(words)} words")
    return words


def match_lyrics_to_timestamps(
    lrc_lines: List[tuple],
    word_timestamps: List[WordTimestamp]
) -> List[tuple]:
    """Match LRC lyrics to Whisper word timestamps."""
    result_lines = []
    word_idx = 0
    
    for lrc_ts, lrc_text in lrc_lines:
        if not lrc_text.strip():
            continue
        
        line_words = lrc_text.split()
        if not line_words:
            continue
        
        timestamped = []
        for word in line_words:
            clean_word = word.strip('.,!?;:"\'«»()[]').lower()
            
            matched = False
            search_start = max(0, word_idx - 5)
            for i in range(search_start, min(len(word_timestamps), word_idx + 20)):
                wt = word_timestamps[i]
                clean_wt = wt.word.strip().strip('.,!?;:"\'«»()[]').lower()
                
                if clean_wt == clean_word or clean_word in clean_wt or clean_wt in clean_word:
                    timestamped.append((wt.start, word))
                    word_idx = i + 1
                    matched = True
                    break
            
            if not matched and lrc_ts is not None:
                offset = len(timestamped) * 0.3
                timestamped.append((lrc_ts + offset, word))
        
        if timestamped:
            formatted = ' '.join(f"{format_lrc_timestamp(ts)}word" for ts, word in timestamped)
            result_lines.append(formatted)
        else:
            result_lines.append(lrc_text)
    
    return result_lines


def main():
    parser = argparse.ArgumentParser(
        description='Generate word-level timestamps for LRC lyrics using Whisper'
    )
    parser.add_argument('audio', help='Path to audio file')
    parser.add_argument('lrc', help='Path to LRC file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('-l', '--language', default='fr', help='Language code (default: fr)')
    
    args = parser.parse_args()
    
    if args.output is None:
        base = os.path.splitext(args.lrc)[0]
        args.output = f"{base}_enhanced.lrc"
    
    print(f"Parsing LRC: {args.lrc}")
    lrc_lines = parse_lrc(args.lrc)
    print(f"Found {len(lrc_lines)} lines")
    
    word_timestamps = get_word_timestamps_whisper(args.audio, args.language)
    
    print("Matching lyrics to timestamps...")
    result_lines = match_lyrics_to_timestamps(lrc_lines, word_timestamps)
    
    output = '\n'.join(result_lines)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(output)
    
    print(f"Enhanced LRC written to: {args.output}")


if __name__ == '__main__':
    main()
