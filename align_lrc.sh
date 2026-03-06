#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"

mkdir -p "$DATA_DIR/input" "$DATA_DIR/output"

if ! docker image inspect mmcauliffe/montreal-forced-aligner:latest &>/dev/null; then
    echo "MFA Docker image not found. Pulling..."
    docker pull mmcauliffe/montreal-forced-aligner:latest
fi

AUDIO_FILE="$1"
LRC_FILE="$2"
shift 2

LANGUAGE="french_mfa"
OUTPUT_FILE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -l|--language)
            LANGUAGE="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

if [[ -z "$AUDIO_FILE" ]] || [[ -z "$LRC_FILE" ]]; then
    echo "Usage: $0 <audio_file> <lrc_file> [--language <lang>] [--output <output.lrc>]"
    echo ""
    echo "Options:"
    echo "  -l, --language   MFA language model (default: french_mfa)"
    echo "  -o, --output     Output LRC file path"
    echo ""
    echo "Example:"
    echo "  $0 song.mp3 lyrics.lrc -l french_mfa -o enhanced.lrc"
    exit 1
fi

AUDIO_ABS="$(realpath "$AUDIO_FILE")"
LRC_ABS="$(realpath "$LRC_FILE")"

AUDIO_NAME="$(basename "$AUDIO_ABS" .mp3)"
AUDIO_NAME="${AUDIO_NAME%.*}"

LRC_NAME="$(basename "$LRC_ABS" .lrc)"
LRC_NAME="${LRC_NAME%.*}"

JOB_ID="${AUDIO_NAME}_$(date +%s)"

JOB_INPUT="$DATA_DIR/input/$JOB_ID"
JOB_OUTPUT="$DATA_DIR/output/$JOB_ID"
mkdir -p "$JOB_INPUT" "$JOB_OUTPUT"

cp "$AUDIO_ABS" "$JOB_INPUT/"
cp "$LRC_ABS" "$JOB_INPUT/"

LAB_FILE="$(basename "$LRC_ABS" .lrc).lab"
LAB_FILE="${LAB_FILE%.*}.lab"
mv "$JOB_INPUT/$(basename "$LRC_ABS")" "$JOB_INPUT/$LAB_FILE" 2>/dev/null || true

WAV_FILE="$(basename "$AUDIO_ABS" .mp3).wav"
WAV_FILE="${WAV_FILE%.*}.wav"
if [[ "$AUDIO_ABS" == *.mp3 ]]; then
    ffmpeg -y -i "$AUDIO_ABS" -acodec pcm_s16le -ar 16000 -ac 1 "$JOB_INPUT/$WAV_FILE" 2>/dev/null
else
    cp "$AUDIO_ABS" "$JOB_INPUT/$WAV_FILE"
fi

echo "Running MFA alignment with $LANGUAGE model..."
docker run --rm \
    -v "$JOB_INPUT:/data/input/$JOB_ID:ro" \
    -v "$JOB_OUTPUT:/data/output" \
    --shm-size=4g \
    mmcauliffe/montreal-forced-aligner:latest \
    mfa align "/data/input/$JOB_ID" "$LANGUAGE" "$LANGUAGE" "/data/output" \
    --output_format json \
    --g2p_model_path "$LANGUAGE" \
    --clean \
    --overwrite

if [[ -n "$OUTPUT_FILE" ]]; then
    OUTPUT_ABS="$(realpath "$OUTPUT_FILE")"
else
    OUTPUT_ABS="$(dirname "$LRC_ABS")/${LRC_NAME}_enhanced.lrc"
fi

echo "Alignment complete. Output files in: $JOB_OUTPUT"
ls -la "$JOB_OUTPUT"

rm -rf "$JOB_INPUT"

echo ""
echo "Done! MFA output saved to: $JOB_OUTPUT"
echo "JSON files contain word and phoneme timestamps."
