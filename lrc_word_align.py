#!/usr/bin/env python3
"""
LRC Word-Level Timestamp Aligner using Montreal Forced Aligner (MFA)

This tool takes an LRC file (synced or unsynced) and an audio file,
then uses MFA to generate word-level timestamps for enhanced LRC output.

For French lyrics, it uses the french_mfa dictionary and acoustic model
to perform forced phoneme alignment, ensuring accurate timestamps even
when the exact transcription differs from what Whisper might transcribe.

Usage:
    python lrc_word_align.py audio.mp3 lyrics.lrc --output enhanced.lrc
    python lrc_word_align.py audio.mp3 lyrics.txt --unsynced --output enhanced.lrc
    python lrc_word_align.py audio.mp3 lyrics.lrc --docker  # Use Docker for MFA
"""

import argparse
import os
import re
import subprocess
import tempfile
import json
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    from g2p_aligner import G2PAligner
    G2P_AVAILABLE = True
except ImportError:
    G2P_AVAILABLE = False


def get_g2p_model_path(language: str, use_docker: bool = False) -> str:
    """Get the path to the G2P model."""
    if use_docker:
        return f"/mfa/pretrained_models/g2p/{language}"
    else:
        import montreal_forced_aligner
        mfa_dir = Path(montreal_forced_aligner.__file__).parent
        return str(mfa_dir / "pretrained_models" / "g2p" / language)


def run_g2p_alignment_docker(words: list, language: str) -> dict:
    """Run G2P alignment in Docker container and return letter-phoneme mappings."""
    import tempfile
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(words, f, ensure_ascii=False)
        words_file = f.name
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_file = f.name
    
    try:
        script_dir = Path(__file__).parent
        
        cmd = [
            "docker", "run", "--rm",
            "-v", "whispertimesync_mfa-models:/mfa/pretrained_models",
            "-v", f"{words_file}:/tmp/words.json",
            "-v", f"{output_file}:/tmp/output.json",
            "-v", f"{script_dir}:/app:ro",
            "-w", "/app",
            "mmcauliffe/montreal-forced-aligner:latest",
            "python", "docker_g2p_align.py",
            f"/mfa/pretrained_models/g2p/{language}",
            "/tmp/words.json",
            "/tmp/output.json"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            raise RuntimeError(f"G2P Docker alignment failed: {result.stderr}")
        
        with open(output_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    finally:
        os.unlink(words_file)
        if os.path.exists(output_file):
            os.unlink(output_file)


@dataclass
class LRCLine:
    timestamp: Optional[float]
    text: str
    
    def __repr__(self):
        if self.timestamp is not None:
            return f"LRCLine({self.timestamp:.3f}s, '{self.text}')"
        return f"LRCLine(unsynced, '{self.text}')"


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    
    def __repr__(self):
        return f"{self.word} [{self.start:.3f}-{self.end:.3f}]"


@dataclass
class PhonemeTimestamp:
    phoneme: str
    start: float
    end: float


@dataclass
class LetterTimestamp:
    letter: str
    phoneme: str
    start: float
    end: float


def parse_lrc_timestamp(ts_str: str) -> float:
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
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    centis = int((seconds % 1) * 100)
    return f"[{minutes:02d}:{secs:02d}.{centis:02d}]"


def parse_lrc(lrc_path: str) -> List[LRCLine]:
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
            lines.append(LRCLine(timestamp=timestamp, text=text))
        elif line:
            lines.append(LRCLine(timestamp=None, text=line))
    
    return lines


def is_synced_lrc(lines: List[LRCLine]) -> bool:
    return any(line.timestamp is not None for line in lines)


def convert_to_wav(audio_path: str, output_path: str, start: float = None, end: float = None) -> str:
    cmd = ['ffmpeg', '-y', '-i', audio_path]
    
    if start is not None:
        cmd.extend(['-ss', str(start)])
    if end is not None:
        cmd.extend(['-to', str(end)])
    
    cmd.extend([
        '-acodec', 'pcm_s16le',
        '-ar', '16000',
        '-ac', '1',
        output_path
    ])
    
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path


def prepare_mfa_corpus(
    audio_path: str,
    lrc_lines: List[LRCLine],
    corpus_dir: str,
    use_segments: bool = True
) -> List[Tuple[str, str, float, float]]:
    os.makedirs(corpus_dir, exist_ok=True)
    
    segments = []
    
    if use_segments and is_synced_lrc(lrc_lines):
        for i, line in enumerate(lrc_lines):
            if not line.text.strip():
                continue
            
            if i < len(lrc_lines) - 1 and lrc_lines[i + 1].timestamp is not None:
                end_time = lrc_lines[i + 1].timestamp
            else:
                end_time = None
            
            start_time = line.timestamp
            
            wav_name = f"segment_{i:04d}.wav"
            lab_name = f"segment_{i:04d}.lab"
            wav_path = os.path.join(corpus_dir, wav_name)
            lab_path = os.path.join(corpus_dir, lab_name)
            
            convert_to_wav(audio_path, wav_path, start=start_time, end=end_time)
            
            with open(lab_path, 'w', encoding='utf-8') as f:
                f.write(line.text)
            
            segments.append((wav_path, lab_path, start_time or 0, end_time or 0))
    else:
        wav_path = os.path.join(corpus_dir, "full.wav")
        lab_path = os.path.join(corpus_dir, "full.lab")
        
        convert_to_wav(audio_path, wav_path)
        
        with open(lab_path, 'w', encoding='utf-8') as f:
            full_text = ' '.join(line.text for line in lrc_lines if line.text.strip())
            f.write(full_text)
        
        segments.append((wav_path, lab_path, 0, 0))
    
    return segments


def pull_mfa_docker_image() -> bool:
    print("Pulling MFA Docker image...")
    result = subprocess.run(
        ['docker', 'pull', 'mmcauliffe/montreal-forced-aligner:latest'],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        print(f"Failed to pull MFA Docker image: {result.stderr}")
        return False
    
    print("MFA Docker image pulled successfully.")
    return True


def download_mfa_models_docker(language: str = 'french_mfa') -> bool:
    """Download MFA models using docker compose to persist them in a volume."""
    print(f"Downloading MFA models for {language} via Docker Compose...")
    
    # Use docker compose to run the download-models service
    result = subprocess.run(
        ['docker', 'compose', 'run', '--rm', 'download-models'],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        print(f"Failed to download MFA models: {result.stderr}")
        print(f"STDOUT: {result.stdout}")
        return False
    
    print("MFA models downloaded successfully.")
    return True


def check_mfa_models_docker() -> bool:
    """Check if MFA models are already downloaded by inspecting the volume."""
    result = subprocess.run(
        ['docker', 'volume', 'inspect', 'whispertimesync-mfa-models'],
        capture_output=True, text=True
    )
    # If volume exists, models might be there. We'll assume they are
    # since checking inside the volume is complex.
    return result.returncode == 0


def check_docker_available() -> bool:
    try:
        result = subprocess.run(['docker', '--version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def check_mfa_docker_image() -> bool:
    result = subprocess.run(
        ['docker', 'image', 'inspect', 'mmcauliffe/montreal-forced-aligner:latest'],
        capture_output=True, text=True
    )
    return result.returncode == 0


def run_mfa_docker(
    corpus_dir: str,
    output_dir: str,
    language: str = 'french_mfa',
    output_format: str = 'json'
) -> bool:
    os.makedirs(output_dir, exist_ok=True)
    
    corpus_parent = os.path.dirname(corpus_dir)
    
    corpus_basename = os.path.basename(corpus_dir)
    docker_corpus_dir = f"/data/input/{corpus_basename}"
    docker_output_dir = "/data/output"
    
    service_name = 'align-french' if language == 'french_mfa' else 'align-english'
    
    env = os.environ.copy()
    env['MFA_CORPUS_DIR'] = docker_corpus_dir
    env['MFA_OUTPUT_DIR'] = docker_output_dir
    env['MFA_LANGUAGE'] = language
    env['MFA_OUTPUT_FORMAT'] = output_format
    
    cmd = [
        'docker', 'compose', 'run', '--rm',
        '-v', f"{corpus_parent}:/data/input",
        '-v', f"{output_dir}:/data/output",
        '-v', 'whispertimesync_mfa-models:/mfa/pretrained_models',
        service_name,
        'mfa', 'align',
        docker_corpus_dir,
        language,
        language,
        docker_output_dir,
        '--output_format', output_format,
        '--g2p_model_path', language,
        '--clean',
        '--overwrite',
    ]
    
    print(f"Running MFA via Docker Compose: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"MFA Docker alignment failed: {result.stderr}")
        print(f"STDOUT: {result.stdout}")
        return False
    
    print("MFA Docker alignment completed successfully.")
    return True


def check_mfa_installed() -> bool:
    try:
        result = subprocess.run(['mfa', '--version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def download_mfa_models(language: str = 'french_mfa') -> bool:
    models = ['dictionary', 'acoustic', 'g2p']
    
    for model_type in models:
        print(f"Downloading {model_type} model for {language}...")
        result = subprocess.run(
            ['mfa', 'model', 'download', model_type, language],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"Warning: Failed to download {model_type} model: {result.stderr}")
            return False
    
    return True


def run_mfa_align(
    corpus_dir: str,
    output_dir: str,
    language: str = 'french_mfa',
    output_format: str = 'json'
) -> bool:
    os.makedirs(output_dir, exist_ok=True)
    
    cmd = [
        'mfa', 'align',
        corpus_dir,
        language,
        language,
        output_dir,
        '--output_format', output_format,
        '--g2p_model_path', language,
        '--clean',
        '--overwrite',
    ]
    
    print(f"Running MFA alignment: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"MFA alignment failed: {result.stderr}")
        return False
    
    print("MFA alignment completed successfully.")
    return True


def parse_mfa_json(json_path: str) -> List[WordTimestamp]:
    words = []
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        if 'tiers' in data:
            tiers_data = data['tiers']
            if isinstance(tiers_data, dict):
                if 'words' in tiers_data:
                    words_tier = tiers_data['words']
                    if 'entries' in words_tier:
                        for entry in words_tier['entries']:
                            if isinstance(entry, list) and len(entry) >= 3:
                                words.append(WordTimestamp(
                                    word=entry[2],
                                    start=entry[0],
                                    end=entry[1]
                                ))
            else:
                for tier in tiers_data:
                    if tier.get('name', '').lower() in ['words', 'word']:
                        for entry in tier.get('entries', []):
                            words.append(WordTimestamp(
                                word=entry.get('text', ''),
                                start=entry.get('begin', 0),
                                end=entry.get('end', 0)
                            ))
        elif 'words' in data:
            for word_data in data['words']:
                words.append(WordTimestamp(
                    word=word_data.get('text', word_data.get('word', '')),
                    start=word_data.get('begin', word_data.get('start', 0)),
                    end=word_data.get('end', 0)
                ))
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                words.append(WordTimestamp(
                    word=entry.get('text', entry.get('word', '')),
                    start=entry.get('begin', entry.get('start', 0)),
                    end=entry.get('end', 0)
                ))
    
    return words


def parse_mfa_textgrid(textgrid_path: str) -> List[WordTimestamp]:
    words = []
    
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    in_words_tier = False
    lines = content.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        if 'name = "words"' in line.lower() or 'name = "word"' in line.lower():
            in_words_tier = True
        
        if in_words_tier and 'intervals [' in line:
            start = end = text = None
            j = i + 1
            while j < len(lines) and 'intervals [' not in lines[j]:
                interval_line = lines[j].strip()
                if 'xmin =' in interval_line:
                    start = float(interval_line.split('=')[1].strip())
                elif 'xmax =' in interval_line:
                    end = float(interval_line.split('=')[1].strip())
                elif 'text =' in interval_line:
                    text_match = re.search(r'"([^"]*)"', interval_line)
                    if text_match:
                        text = text_match.group(1)
                j += 1
            
            if start is not None and end is not None and text:
                if text.strip():
                    words.append(WordTimestamp(word=text, start=start, end=end))
            
            i = j - 1
        
        if 'item [' in line and in_words_tier:
            in_words_tier = False
        
        i += 1
    
    return words


def parse_mfa_phonemes_json(json_path: str) -> List[PhonemeTimestamp]:
    phonemes = []
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        if 'tiers' in data:
            tiers_data = data['tiers']
            if isinstance(tiers_data, dict):
                if 'phones' in tiers_data:
                    phones_tier = tiers_data['phones']
                    if 'entries' in phones_tier:
                        for entry in phones_tier['entries']:
                            if isinstance(entry, list) and len(entry) >= 3:
                                phonemes.append(PhonemeTimestamp(
                                    phoneme=entry[2],
                                    start=entry[0],
                                    end=entry[1]
                                ))
            else:
                for tier in tiers_data:
                    if tier.get('name', '').lower() in ['phones', 'phonemes', 'phone']:
                        for entry in tier.get('entries', []):
                            phonemes.append(PhonemeTimestamp(
                                phoneme=entry.get('text', ''),
                                start=entry.get('begin', 0),
                                end=entry.get('end', 0)
                            ))
        elif 'phones' in data:
            for phone_data in data['phones']:
                phonemes.append(PhonemeTimestamp(
                    phoneme=phone_data.get('text', phone_data.get('phone', '')),
                    start=phone_data.get('begin', phone_data.get('start', 0)),
                    end=phone_data.get('end', 0)
                ))
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and 'phone' in entry or 'phoneme' in entry:
                phonemes.append(PhonemeTimestamp(
                    phoneme=entry.get('phone', entry.get('phoneme', '')),
                    start=entry.get('begin', entry.get('start', 0)),
                    end=entry.get('end', 0)
                ))
    
    return phonemes


def parse_mfa_phonemes_textgrid(textgrid_path: str) -> List[PhonemeTimestamp]:
    phonemes = []
    
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    in_phones_tier = False
    lines = content.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        if 'name = "phones"' in line.lower() or 'name = "phonemes"' in line.lower() or 'name = "phone"' in line.lower():
            in_phones_tier = True
        
        if in_phones_tier and 'intervals [' in line:
            start = end = text = None
            j = i + 1
            while j < len(lines) and 'intervals [' not in lines[j]:
                interval_line = lines[j].strip()
                if 'xmin =' in interval_line:
                    start = float(interval_line.split('=')[1].strip())
                elif 'xmax =' in interval_line:
                    end = float(interval_line.split('=')[1].strip())
                elif 'text =' in interval_line:
                    text_match = re.search(r'"([^"]*)"', interval_line)
                    if text_match:
                        text = text_match.group(1)
                j += 1
            
            if start is not None and end is not None and text and text.strip():
                phonemes.append(PhonemeTimestamp(phoneme=text.strip(), start=start, end=end))
            
            i = j - 1
        
        if 'item [' in line and in_phones_tier:
            in_phones_tier = False
        
        i += 1
    
    return phonemes


def parse_mfa_output_file(filepath: str, segment_offset: float = 0) -> Tuple[List[WordTimestamp], List[PhonemeTimestamp]]:
    words = []
    phonemes = []
    
    if filepath.endswith('.json'):
        words = parse_mfa_json(filepath)
        phonemes = parse_mfa_phonemes_json(filepath)
    elif filepath.endswith('.TextGrid'):
        words = parse_mfa_textgrid(filepath)
        phonemes = parse_mfa_phonemes_textgrid(filepath)
    
    for word in words:
        word.start += segment_offset
        word.end += segment_offset
    
    for phoneme in phonemes:
        phoneme.start += segment_offset
        phoneme.end += segment_offset
    
    return words, phonemes


def parse_mfa_output(output_dir: str, segment_offset: float = 0, segment_name: str = None) -> Tuple[List[WordTimestamp], List[PhonemeTimestamp]]:
    all_words = []
    all_phonemes = []
    
    for filename in os.listdir(output_dir):
        if segment_name and not filename.startswith(segment_name):
            continue
        
        filepath = os.path.join(output_dir, filename)
        
        words, phonemes = parse_mfa_output_file(filepath, segment_offset)
        all_words.extend(words)
        all_phonemes.extend(phonemes)
    
    all_words.sort(key=lambda w: w.start)
    all_phonemes.sort(key=lambda p: p.start)
    
    return all_words, all_phonemes


def extract_syllables_from_phonemes(
    words: List[WordTimestamp],
    phonemes: List[PhonemeTimestamp]
) -> List[Tuple[str, float, float]]:
    french_vowels = {
        'a', 'e', 'i', 'o', 'u', 'y', 'ø', 'œ', 'ə', 'ɛ', 'ɔ', 'ɑ',
        'ɔ̃', 'ɑ̃', 'ɛ̃', 'e', 'o'
    }
    
    syllables = []
    
    for word in words:
        word_phonemes = [p for p in phonemes if word.start <= p.start < word.end]
        
        if not word_phonemes:
            continue
        
        current_syllable_start = word_phonemes[0].start
        last_vowel_end = None
        
        for i, phoneme in enumerate(word_phonemes):
            is_vowel = phoneme.phoneme in french_vowels or phoneme.phoneme.startswith('a') or phoneme.phoneme.startswith('e') or phoneme.phoneme.startswith('i') or phoneme.phoneme.startswith('o') or phoneme.phoneme.startswith('u') or phoneme.phoneme.startswith('y')
            
            if is_vowel:
                if last_vowel_end is not None:
                    syllables.append((
                        word.word,
                        current_syllable_start,
                        last_vowel_end
                    ))
                    current_syllable_start = last_vowel_end
                last_vowel_end = phoneme.end
        
        if last_vowel_end is not None:
            syllables.append((word.word, current_syllable_start, word.end))
    
    return syllables


def generate_syllable_lrc(
    lrc_lines: List[LRCLine],
    words: List[WordTimestamp],
    phonemes: List[PhonemeTimestamp],
    output_path: str
) -> str:
    syllables = extract_syllables_from_phonemes(words, phonemes)
    
    lines = []
    syl_idx = 0
    
    for lrc_line in lrc_lines:
        if not lrc_line.text.strip():
            lines.append("")
            continue
        
        line_words = lrc_line.text.split()
        if not line_words:
            lines.append("")
            continue
        
        timestamped_parts = []
        for word in line_words:
            word_syllables = []
            while syl_idx < len(syllables):
                syl_word, start, end = syllables[syl_idx]
                syl_clean = syl_word.strip().strip('.,!?;:"\'').lower()
                word_clean = word.strip('.,!?;:"\'').lower()
                
                if syl_clean == word_clean or word_clean in syl_clean:
                    word_syllables.append((start, word))
                    syl_idx += 1
                    break
                elif start < (lrc_line.timestamp or 0):
                    syl_idx += 1
                else:
                    break
            
            if word_syllables:
                timestamped_parts.extend(word_syllables)
            elif lrc_line.timestamp is not None:
                offset = len(timestamped_parts) * 0.2
                timestamped_parts.append((lrc_line.timestamp + offset, word))
        
        if timestamped_parts:
            formatted = ' '.join(f"{format_lrc_timestamp(ts)}{part}" for ts, part in timestamped_parts)
            lines.append(formatted)
        else:
            lines.append(lrc_line.text)
    
    output = '\n'.join(lines)
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output)
    
    return output


def generate_enhanced_lrc(
    lrc_lines: List[LRCLine],
    word_timestamps: List[WordTimestamp],
    output_path: str,
    include_end_timestamps: bool = False
) -> str:
    lines = []
    word_idx = 0
    
    for lrc_line in lrc_lines:
        if not lrc_line.text.strip():
            lines.append("")
            continue
        
        line_words = lrc_line.text.split()
        if not line_words:
            lines.append("")
            continue
        
        timestamped_words = []
        for word in line_words:
            clean_word = word.strip('.,!?;:"').lower()
            
            matched = False
            while word_idx < len(word_timestamps):
                wt = word_timestamps[word_idx]
                clean_wt = wt.word.strip().strip('.,!?;:"').lower()
                
                if clean_wt == clean_word or clean_word in clean_wt or clean_wt in clean_word:
                    timestamped_words.append((wt.start, word))
                    word_idx += 1
                    matched = True
                    break
                elif wt.start < (lrc_line.timestamp or 0):
                    word_idx += 1
                else:
                    break
            
            if not matched and lrc_line.timestamp is not None:
                offset = len(timestamped_words) * 0.3
                timestamped_words.append((lrc_line.timestamp + offset, word))
        
        if timestamped_words:
            formatted = ' '.join(f"{format_lrc_timestamp(ts)}{word}" for ts, word in timestamped_words)
            lines.append(formatted)
        else:
            lines.append(lrc_line.text)
    
    output = '\n'.join(lines)
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output)
    
    return output


def align_word_letters_to_phonemes(
    word: str,
    phonemes: List[PhonemeTimestamp],
    letter_phonemes: List[Tuple[str, str]]
) -> List[LetterTimestamp]:
    """Map letters to their phoneme timestamps based on G2P alignment."""
    if not letter_phonemes:
        return []
    
    phoneme_lookup = {}
    for p in phonemes:
        if p.phoneme not in phoneme_lookup:
            phoneme_lookup[p.phoneme] = []
        phoneme_lookup[p.phoneme].append((p.start, p.end))
    
    result = []
    for letter, expected_phoneme in letter_phonemes:
        if expected_phoneme in phoneme_lookup and phoneme_lookup[expected_phoneme]:
            start, end = phoneme_lookup[expected_phoneme].pop(0)
            result.append(LetterTimestamp(
                letter=letter,
                phoneme=expected_phoneme,
                start=start,
                end=end
            ))
        else:
            prev_end = result[-1].end if result else 0
            result.append(LetterTimestamp(
                letter=letter,
                phoneme=expected_phoneme,
                start=prev_end,
                end=prev_end + 0.1
            ))
    
    return result


def generate_letter_lrc(
    lrc_lines: List[LRCLine],
    word_timestamps: List[WordTimestamp],
    phoneme_timestamps: List[PhonemeTimestamp],
    g2p_cache: dict,
    output_path: str
) -> str:
    """Generate Enhanced LRC with letter-level timestamps (karaoke style)."""
    lines = []
    word_idx = 0
    phoneme_idx = 0
    
    for lrc_line in lrc_lines:
        if not lrc_line.text.strip():
            lines.append("")
            continue
        
        line_words = lrc_line.text.split()
        if not line_words:
            lines.append("")
            continue
        
        timestamped_letters = []
        
        for word in line_words:
            clean_word = word.strip('.,!?;:"').lower()
            word_start = None
            word_phonemes = []
            
            while word_idx < len(word_timestamps):
                wt = word_timestamps[word_idx]
                clean_wt = wt.word.strip().strip('.,!?;:"').lower()
                
                if clean_wt == clean_word or clean_word in clean_wt or clean_wt in clean_word:
                    word_start = wt.start
                    word_end = wt.end
                    
                    while phoneme_idx < len(phoneme_timestamps):
                        p = phoneme_timestamps[phoneme_idx]
                        if p.start >= word_end:
                            break
                        word_phonemes.append(p)
                        phoneme_idx += 1
                    
                    word_idx += 1
                    break
                elif wt.start < (lrc_line.timestamp or 0):
                    word_idx += 1
                else:
                    break
            
            if word_start is not None and word_phonemes:
                letter_phonemes = g2p_cache.get(clean_word, [])
                letter_timestamps = align_word_letters_to_phonemes(
                    clean_word, word_phonemes, letter_phonemes
                )
                
                for lt in letter_timestamps:
                    timestamped_letters.append((lt.start, lt.letter))
            else:
                if lrc_line.timestamp is not None:
                    offset = len(timestamped_letters) * 0.1
                    for char in word:
                        if char.isalpha():
                            timestamped_letters.append((lrc_line.timestamp + offset, char))
                            offset += 0.1
        
        if timestamped_letters:
            formatted = ''.join(
                f"{format_lrc_timestamp(ts)}{char}" for ts, char in timestamped_letters
            )
            lines.append(formatted)
        else:
            lines.append(lrc_line.text)
    
    output = '\n'.join(lines)
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output)
    
    return output


def align_lrc_words(
    audio_path: str,
    lrc_path: str,
    output_path: str,
    language: str = 'french_mfa',
    use_whisper_segmentation: bool = False,
    syllable_level: bool = False,
    letter_level: bool = False,
    use_docker: bool = False
) -> str:
    print(f"Parsing LRC file: {lrc_path}")
    lrc_lines = parse_lrc(lrc_path)
    
    if not lrc_lines:
        raise ValueError("No lyrics found in LRC file")
    
    synced = is_synced_lrc(lrc_lines)
    print(f"LRC format: {'synced' if synced else 'unsynced'} ({len(lrc_lines)} lines)")
    
    if use_docker:
        if not check_docker_available():
            raise RuntimeError("Docker is not available. Please install Docker.")
        
        if not check_mfa_docker_image():
            print("MFA Docker image not found. Pulling...")
            if not pull_mfa_docker_image():
                raise RuntimeError("Failed to pull MFA Docker image.")
    else:
        if not check_mfa_installed():
            raise RuntimeError(
                "MFA not installed. Install with:\n"
                "pip install Montreal-Forced-Aligner\n"
                "Then run: mfa model download dictionary french_mfa\n"
                "          mfa model download acoustic french_mfa\n"
                "          mfa model download g2p french_mfa\n\n"
                "Or use --docker to run MFA in a Docker container."
            )
    
    with tempfile.TemporaryDirectory() as corpus_dir:
        print(f"Preparing MFA corpus...")
        segments = prepare_mfa_corpus(
            audio_path,
            lrc_lines,
            corpus_dir,
            use_segments=synced
        )
        print(f"Created {len(segments)} audio segments")
        
        output_dir = "/tmp/whispertimesync_mfa_output"
        os.makedirs(output_dir, exist_ok=True)
        
        print("Running MFA alignment...")
        
        if use_docker:
            success = run_mfa_docker(corpus_dir, output_dir, language)
        else:
            success = run_mfa_align(corpus_dir, output_dir, language)
        
        if not success:
            raise RuntimeError("MFA alignment failed")
        
        print("Parsing MFA output...")
        all_words = []
        all_phonemes = []
        for wav_path, lab_path, start_offset, _ in segments:
            segment_name = os.path.splitext(os.path.basename(wav_path))[0]
            segment_words, segment_phonemes = parse_mfa_output(
                output_dir, 
                segment_offset=start_offset, 
                segment_name=segment_name
            )
            all_words.extend(segment_words)
            all_phonemes.extend(segment_phonemes)
        
        all_words.sort(key=lambda w: w.start)
        all_phonemes.sort(key=lambda p: p.start)
        
        print("Generating enhanced LRC...")
        if letter_level and all_phonemes:
            unique_words = list(set(
                word.strip('.,!?;:"').lower() 
                for wt in all_words 
                for word in wt.word.split()
            ))
            
            if use_docker:
                alignments = run_g2p_alignment_docker(unique_words, language)
                g2p_cache = {word: [tuple(p) for p in alignments.get(word, [])] for word in unique_words}
            elif G2P_AVAILABLE:
                g2p_model_path = get_g2p_model_path(language, use_docker)
                g2p_aligner = G2PAligner(g2p_model_path)
                g2p_cache = {word: g2p_aligner.get_letter_phonemes(word) for word in unique_words}
            else:
                raise RuntimeError("G2P aligner not available. Install pynini or use --docker flag.")
            
            enhanced_lrc = generate_letter_lrc(
                lrc_lines, all_words, all_phonemes, g2p_cache, output_path
            )
        elif syllable_level and all_phonemes:
            enhanced_lrc = generate_syllable_lrc(lrc_lines, all_words, all_phonemes, output_path)
        else:
            enhanced_lrc = generate_enhanced_lrc(lrc_lines, all_words, output_path)
        
        print(f"Enhanced LRC written to: {output_path}")
        return enhanced_lrc


def main():
    parser = argparse.ArgumentParser(
        description='Generate word-level timestamps for LRC lyrics using Montreal Forced Aligner'
    )
    parser.add_argument('audio', nargs='?', help='Path to audio file (mp3, wav, etc.)')
    parser.add_argument('lrc', nargs='?', help='Path to LRC file (synced or unsynced)')
    parser.add_argument('-o', '--output', help='Output LRC file path', default=None)
    parser.add_argument(
        '-l', '--language',
        default='french_mfa',
        help='MFA language model to use (default: french_mfa)'
    )
    parser.add_argument(
        '--unsynced',
        action='store_true',
        help='Force unsynced mode (ignore LRC timestamps)'
    )
    parser.add_argument(
        '--syllable',
        action='store_true',
        help='Generate syllable-level timestamps (requires phoneme alignment)'
    )
    parser.add_argument(
        '--letter',
        action='store_true',
        help='Generate letter-level timestamps for karaoke effect (requires G2P model)'
    )
    parser.add_argument(
        '--docker',
        action='store_true',
        help='Use Docker to run MFA (recommended for Python 3.13+)'
    )
    parser.add_argument(
        '--pull-docker',
        action='store_true',
        help='Pull the MFA Docker image and exit'
    )
    parser.add_argument(
        '--download-models',
        action='store_true',
        help='Download MFA models before alignment (local install only)'
    )
    parser.add_argument(
        '--download-docker-models',
        action='store_true',
        help='Download MFA models via Docker Compose (persists in Docker volume)'
    )
    
    args = parser.parse_args()
    
    if args.pull_docker:
        if not check_docker_available():
            print("Error: Docker is not available.")
            return 1
        if pull_mfa_docker_image():
            print("MFA Docker image pulled successfully.")
            return 0
        else:
            print("Failed to pull MFA Docker image.")
            return 1
    
    if args.download_docker_models:
        if not check_docker_available():
            print("Error: Docker is not available.")
            return 1
        if download_mfa_models_docker(args.language):
            print("MFA models downloaded to Docker volume successfully.")
            return 0
        else:
            print("Failed to download MFA models.")
            return 1
    
    if not args.audio or not args.lrc:
        parser.error("audio and lrc arguments are required for alignment")
    
    if args.output is None:
        base = os.path.splitext(args.lrc)[0]
        args.output = f"{base}_enhanced.lrc"
    
    if args.download_models and not args.docker:
        print(f"Downloading MFA models for {args.language}...")
        download_mfa_models(args.language)
    
    try:
        align_lrc_words(
            args.audio,
            args.lrc,
            args.output,
            language=args.language,
            use_whisper_segmentation=args.unsynced,
            syllable_level=args.syllable,
            letter_level=args.letter,
            use_docker=args.docker
        )
    except RuntimeError as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
