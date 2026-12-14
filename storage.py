import json
import os
import logging

logger = logging.getLogger(__name__)

def save_transcript(video_id, data):

    """
    Save transcript safely using atomic file replacement.
    """

    output_dir = "transcripts"
    os.makedirs(output_dir, exist_ok=True)

    file_path = os.path.join(output_dir, f"{video_id}.json")
    temp_path=file_path+".tmp"

    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)

        os.replace(temp_path, file_path)

        logger.info("Saved transcript: %s", video_id)

        return file_path

    except (OSError, TypeError, ValueError):
        logger.exception("Failed to save transcript: %s", video_id)

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        raise



def load_transcript(video_id):

    file_path = os.path.join(
        "transcripts",
        f"{video_id}.json"
    )

    if not os.path.exists(file_path):
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("processing", {}).get("status") != "completed":
            return None

        return data

    except json.JSONDecodeError:
        logger.exception("Corrupted transcript: %s", video_id)
        return None

    except OSError:
        logger.exception("Unable to read transcript: %s", video_id)
        return None