import os
import yt_dlp
from pydub import AudioSegment
from dotenv import load_dotenv

load_dotenv()

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
FFMPEG_DIR = os.getenv("FFMPEG_DIR")

os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ["PATH"]
AudioSegment.converter = os.path.join(FFMPEG_DIR, "ffmpeg.exe")

def download_audio(url):
    output_template = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "quiet": True,
        "noplaylist": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info["id"]

    return os.path.join(DOWNLOAD_DIR, f"{video_id}.wav")


def chunk_audio(wave_path, chunk_minutes=5):
    audio = AudioSegment.from_wav(wave_path)
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []
    base = os.path.splitext(wave_path)[0]

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = f"{base}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_inputs(src):
    if src is None:
        print("Path is not defined.")
        return

    print("Downloading the audio and converting to wav...")
    wav_path = download_audio(src)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunks created.")
    return chunks


