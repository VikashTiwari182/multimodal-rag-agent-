from datetime import datetime, timezone
import os

from downloader import get_video_info
from audio_processor import process_inputs
from transcribe import transcribeAll
from storage import save_transcript, load_transcript
from logger import logger

from chunking import chunk_transcript
from llm.summarizer import summarize_video
import asyncio


def generate_ai_summary(final_data, video_id):
    """
    Generate AI summaries from the saved transcript.
    """
    segments = final_data["transcription"]["segments"]

    logger.info("Starting AI summarization")

    # start chunking -> converting text into token
    chunks = chunk_transcript(segments)

    result = summarize_video(chunks, video_id)

    final_data["ai_summary"] = {
        "status": "completed",
        "provider": "groq",
        "model": os.getenv("GROQ_MODEL"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "final_summary": result["final_summary"],
        "chunk_summaries": result["chunk_summaries"]
    }

    return final_data


def main():

    logger.info("Application started")

    url = input("Enter video URL: ").strip()

    if not url:
        print("Please enter a valid URL.")
        return
    try:

        logger.info("Extracting video information")

        video_data = get_video_info(url)

        video_id = video_data["id"]

        cached_data = load_transcript(video_id)

        if cached_data:
            logger.info("Using cached transcript: %s", video_id)
            print("Using cached transcript!")

            final_data = cached_data

        else:
            logger.info("Processing new video: %s", video_id)
            print("\n Processing new video")
            chunks = process_inputs(url)

            if not chunks:
                raise RuntimeError("Audio processing failed")

            transcript_data = transcribeAll(chunks)

            final_data = {
                "video": video_data,

                "transcription": {
                    "language": transcript_data["language"],
                    "task": "transcribe",
                    "segments": transcript_data["segments"]
                },

                "processing": {
                    "model": "small",
                    "chunk_duration_seconds": 300,
                    "status": "completed"
                }
            }

            file_path = save_transcript(video_id, final_data)

            logger.info("Transcript saved: %s", file_path)

        # Video Summary Logic
        summary_status = final_data.get("ai_summary", {}).get("status")

        if(summary_status=="completed"):
            print("\nAI summary already available!")
        else:
            print("\nGenerating AI summary...")
            try:
                final_data = generate_ai_summary(final_data, video_id)
                save_transcript(video_id, final_data)
            except Exception as error:
                logger.exception("AI summarization failed for %s", video_id)
                final_data["ai_summary"] = {
                    "status": "failed",
                    "error_type": type(error).__name__
                }

                save_transcript(video_id, final_data)
                print("\nTranscript saved successfully, " "but AI summarization failed.")

                print("You can retry summarization later.")

        if final_data.get("ai_summary", {}).get("status") == "completed":
            print("\n========== VIDEO SUMMARY ==========\n")
            print(final_data["ai_summary"]["final_summary"])

        print("Video processing completed successfully!")

    except Exception:
        logger.exception("Video processing failed")
        print("Something went wrong. Check logs/app.log for details.")


if __name__ == "__main__":
    main()