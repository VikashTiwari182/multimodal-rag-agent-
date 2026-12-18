import json
import os
import re
import tempfile
import logging

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = "checkpoints"


def get_checkpoint_path(video_id):

    if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        raise ValueError("Invalid video ID.")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    return os.path.join(CHECKPOINT_DIR,f"{video_id}.json")


def save_checkpoint(video_id, data):

    file_path = get_checkpoint_path(video_id)

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=CHECKPOINT_DIR,
            suffix=".tmp",
            delete=False
        ) as file:

            temp_path = file.name

            json.dump(data, file, indent=4,ensure_ascii=False)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, file_path)

        logger.info(
            "Checkpoint saved for video: %s",
            video_id
        )

    except (OSError, TypeError, ValueError):

        logger.exception(
            "Failed to save checkpoint: %s",
            video_id
        )

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.exception("Failed to remove temporary checkpoint")

        raise


def load_checkpoint(video_id):

    file_path = get_checkpoint_path(video_id)

    if not os.path.exists(file_path):
        return None

    try:

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("video_id") != video_id:
            raise ValueError("Checkpoint video ID mismatch.")

        return data

    except (json.JSONDecodeError, OSError, ValueError):

        logger.exception(
            "Unable to load checkpoint: %s",
            video_id
        )

        return None