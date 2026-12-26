from dotenv import load_dotenv
load_dotenv(override=True)
import logging
import hashlib
import json
import os

from llm.client import generate_response
from llm.prompts import ( SYSTEM_PROMPT, build_chunk_summary_prompt, build_final_summary_prompt, build_group_summary_prompt, build_structured_summary_prompt)

from llm.tokenizer import count_chat_tokens

import json
from pydantic import ValidationError
from llm.schemas import (VideoSummary, VIDEO_SUMMARY_JSON_SCHEMA)

from llm.checkpoint import (load_checkpoint, save_checkpoint)
import asyncio

from llm.async_client import (create_async_client,generate_response_async)
from llm.rate_limiter import AsyncRateLimiter
from llm.metrics import PipelineMetrics


REDUCE_OUTPUT_TOKENS = 1200

logger = logging.getLogger(__name__)


from llm.checkpoint import (load_checkpoint,save_checkpoint)
from concurrent.futures import ThreadPoolExecutor, as_completed

REDUCTION_PROMPT_VERSION = "1"
MAX_WORKERS=3
RPM_LIMIT = int(os.getenv("GROQ_RPM_LIMIT", "10"))
TPM_LIMIT = int(os.getenv("GROQ_TPM_LIMIT", "8000"))

REQUEST_BURST = int(os.getenv("GROQ_REQUEST_BURST", "2"))

TOKEN_BURST = int(os.getenv("GROQ_TOKEN_BURST", "4000"))
rate_limiter = AsyncRateLimiter(
    requests_per_minute=RPM_LIMIT,
    tokens_per_minute=TPM_LIMIT,
    request_burst=REQUEST_BURST,
    token_burst=TOKEN_BURST
)

FINAL_OUTPUT_TOKENS = 2500
SAFETY_MARGIN = 500

REDUCE_INPUT_TOKEN_BUDGET = int(rate_limiter.token_capacity - FINAL_OUTPUT_TOKENS - SAFETY_MARGIN)
logger.warning("Token capacity=%s | reduce budget=%s",rate_limiter.token_capacity, REDUCE_INPUT_TOKEN_BUDGET)



def generate_group_key(level, group):

    group_data = [
        {
            "chunk_id": item["chunk_id"],
            "start": item["start"],
            "end": item["end"],
            "summary": item["summary"]
        }
        for item in group
    ]

    payload = {
        "level": level,
        "prompt_version": REDUCTION_PROMPT_VERSION,
        "group": group_data
    }

    serialized = json.dumps(payload,sort_keys=True,ensure_ascii=False)

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return f"level_{level}_{fingerprint}"


# Async summarize single chunk
async def summarize_single_chunk_async(chunk, client, semaphore, rate_limiter):
    async with semaphore:

        logger.info("Async processing chunk %s", chunk["chunk_id"])

        prompt = build_chunk_summary_prompt(chunk)

        summary = await generate_response_async(
            client=client,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=2000,
            rate_limiter=rate_limiter
        )

        return {
            "chunk_id": chunk["chunk_id"],
            "start": chunk["start"],
            "end": chunk["end"],
            "summary": summary
        }


def summarize_single_chunk(chunk):

    logger.info(
        "Summarizing chunk: %s",
        chunk["chunk_id"]
    )

    prompt = build_chunk_summary_prompt(chunk)

    summary = generate_response(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.2,
        max_tokens=2000
    )

    return {
        "chunk_id": chunk["chunk_id"],
        "start": chunk["start"],
        "end": chunk["end"],
        "summary": summary
    }



# async_summarize_chunks
async def summarize_chunks_async(chunks, video_id):

    checkpoint = load_checkpoint(video_id)

    if checkpoint is None:
        checkpoint = {
            "video_id": video_id,
            "pipeline_version": "1.0",
            "status": "processing",
            "stage": "chunk_summarization",
            "completed_chunks": {},
            "completed_groups": {},
            "final_summary": None,
            "structured_summary": None
        }

        save_checkpoint(video_id, checkpoint)

    chunk_summaries = checkpoint.setdefault("completed_chunks", {})

    pending_chunks = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in chunk_summaries]

    logger.info("Async summarization | Total: %s | Completed: %s | Pending: %s", len(chunks), len(chunk_summaries), len(pending_chunks))

    if not pending_chunks:

        return [
            chunk_summaries[str(chunk["chunk_id"])]
            for chunk in chunks
        ]

    semaphore = asyncio.Semaphore(MAX_WORKERS)

    first_error = None

    async with create_async_client() as client:

        tasks = [
            summarize_single_chunk_async(chunk, client,semaphore, rate_limiter)
            for chunk in pending_chunks
        ]

        for completed_task in asyncio.as_completed(tasks):

            try:

                result = await completed_task

                chunk_id = str(result["chunk_id"])

                # Main coroutine saves the result
                chunk_summaries[chunk_id] = result

                checkpoint["completed_chunks"] = chunk_summaries

                save_checkpoint(video_id, checkpoint)

                logger.info("Async chunk %s saved",chunk_id)

            except Exception as error:

                logger.exception("Async chunk processing failed")
                if first_error is None:
                    first_error = error

    if first_error is not None:
        raise RuntimeError("Some asynchronous chunks failed. ""Completed results were checkpointed.") from first_error

    return [chunk_summaries[str(chunk["chunk_id"])] for chunk in chunks]

def summarize_chunks(chunks, video_id):

    checkpoint = load_checkpoint(video_id)

    if checkpoint is None:

        checkpoint = {
            "video_id": video_id,
            "status": "processing",
            "stage": "chunk_summarization",
            "completed_chunks": {},
            "completed_groups": {},
            "structured_summary": None,
            "final_summary": None,
            "pipeline_version": "1.0"
        }

        save_checkpoint(video_id, checkpoint)

    chunk_summaries = checkpoint["completed_chunks"]

    pending_chunks = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in chunk_summaries]

    logger.info(
        "Total chunks: %s | Completed: %s | Pending: %s",
        len(chunks),
        len(chunk_summaries),
        len(pending_chunks)
    )

    first_error = None
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_chunk = {
            executor.submit(summarize_single_chunk,  chunk): chunk
            for chunk in pending_chunks
        }

        for future in as_completed(future_to_chunk):
            chunk = future_to_chunk[future]

            try:
                result=future.result()
                chunk_id = str(result["chunk_id"])
                chunk_summaries[chunk_id] = result
                checkpoint["completed_chunks"] = chunk_summaries
                save_checkpoint(video_id, checkpoint)
                logger.info("Chunk %s saved successfully",chunk_id)

            except Exception as error:
                logger.exception("Failed to process chunk %s",chunk["chunk_id"])

                if first_error is None:
                    first_error = error

        if first_error is not None:
            raise RuntimeError("Some chunks failed. Completed chunks have been saved.") from first_error
    
    return [
        chunk_summaries[str(chunk["chunk_id"])]
        for chunk in chunks
    ]


# grouping each chunk summaries with estimated input token size is 6000 
def group_summaries_by_tokens(summaries):
    """
    Group summaries according to estimated prompt tokens.

    Each generated group stays within the configured
    reduction input budget.
    """

    if not summaries:
        raise ValueError("No summaries provided.")

    groups = []
    current_group = []

    for item in summaries:
        candidate_group = current_group + [item]

        candidate_prompt = build_group_summary_prompt(candidate_group)

        estimated_tokens = count_chat_tokens(SYSTEM_PROMPT, candidate_prompt)

        if estimated_tokens <= REDUCE_INPUT_TOKEN_BUDGET:
            current_group = candidate_group
        else:
            if not current_group:
                raise ValueError(
                    "A single summary exceeds the reduction "
                    "token budget. Reduce its size first."
                )
            groups.append(current_group)

            current_group=[item]
            single_prompt = build_group_summary_prompt(current_group)

            single_tokens = count_chat_tokens(SYSTEM_PROMPT, single_prompt)

            if single_tokens > REDUCE_INPUT_TOKEN_BUDGET:
                raise ValueError(
                    "A single summary exceeds the reduction "
                    "token budget. Reduce its size first."
                )

    if current_group:
        groups.append(current_group)

    return groups


async def summarize_group(group, group_id, level, client, semaphore, rate_limiter):
    """
    Summarize one group of summaries.
    """
    async with semaphore:
        logger.info("Processing level %s group %s", level, group_id)
        prompt = build_group_summary_prompt(group)

        summary = await generate_response_async(
            client=client,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=REDUCE_OUTPUT_TOKENS,
            rate_limiter=rate_limiter
        )

        return {
            "chunk_id": group_id,
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "summary": summary
        }


async def summarize_groups(groups, level, video_id, checkpoint, client, semaphore, rate_limiter):
    completed_groups = checkpoint.setdefault("completed_groups", {})

    ordered_keys = []
    tasks = []

    for group_id, group in enumerate(groups, start=1):
        group_key=generate_group_key(level, group)

        ordered_keys.append(group_key)
        if group_key in completed_groups:
            logger.info("Reusing level %s group %s", level, group_id)

        else:
            task=summarize_group(group, group_id, level, client, semaphore, rate_limiter)
            tasks.append((group_key, task))

    async def run_and_identify(group_key, task):
        res=await task
        return group_key, res

    running_task=[run_and_identify(group_key, task) for group_key, task in tasks]
    first_error=None
    
    for completed_task in asyncio.as_completed(running_task):
        try:
            group_key, result = await completed_task
            completed_groups[group_key] = result
            checkpoint["completed_groups"] = completed_groups
            checkpoint["stage"] ="hierarchical_reduction"
            save_checkpoint(video_id, checkpoint)
            logger.info("Level %s group %s saved", level, result["chunk_id"])
        except Exception as error:
            logger.exception(
                "Reduction group failed at level %s",
                level
            )
    
            if first_error is None:
                first_error = error
    
    if first_error is not None:
        raise RuntimeError(f"Some groups failed at reduction level {level}. "
            "Completed groups were checkpointed."
        ) from first_error
    
    return [completed_groups[group_key] for group_key in ordered_keys]



async def generate_final_summary( group, video_id, checkpoint, client, semaphore, rate_limiter):
    if checkpoint.get("final_summary"):
        logger.info("Reusing saved final summary")
        return checkpoint["final_summary"]

    final_prompt = build_final_summary_prompt(group)
    final_tokens = count_chat_tokens(SYSTEM_PROMPT,final_prompt)

    if final_tokens > REDUCE_INPUT_TOKEN_BUDGET:
        raise ValueError("Final summary prompt exceeds " "the reduction budget.")

    async with semaphore:
        final_summary = await generate_response_async(
            client=client,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=final_prompt,
            temperature=0.2,
            max_tokens=final_tokens,
            rate_limiter=rate_limiter
        )

    checkpoint["final_summary"] = final_summary

    checkpoint["stage"] = "structured_generation"

    save_checkpoint(video_id, checkpoint)

    logger.info("Final summary generated")
    return final_summary


async def generate_hierarchical_summary(chunk_summaries, video_id):
    if not chunk_summaries:
        raise ValueError("No chunk summaries provided.")

    checkpoint = load_checkpoint(video_id)

    if checkpoint is None:
        raise ValueError("Checkpoint not found.")

    if checkpoint.get("final_summary"):
        logger.info("Reusing saved final summary")
        return checkpoint["final_summary"]


    current_summaries = chunk_summaries
    level = 1

    MAX_REDUCTION_LEVELS = 10
    semaphore = asyncio.Semaphore(MAX_WORKERS)

    async with create_async_client() as client:     
        while level <= MAX_REDUCTION_LEVELS:
            logger.info("Starting reduction level %s with %s summaries", level, len(current_summaries))
            groups=group_summaries_by_tokens(current_summaries)
            logger.info("Created %s groups at level %s", len(groups),level)

            #everything fits in one groups len(grp)=1;
            if(len(groups)==1):
                return await generate_final_summary(
                    group=groups[0],
                    video_id=video_id,
                    checkpoint=checkpoint,
                    client=client,
                    semaphore=semaphore,
                    rate_limiter=rate_limiter
                )
            
            # Reduce each group independently
            next_level_summaries = (
                await summarize_groups(
                    groups=groups,
                    level=level,
                    video_id=video_id,
                    checkpoint=checkpoint,
                    client=client,
                    semaphore=semaphore,
                    rate_limiter=rate_limiter
                )
            )
            
            # Moving to the next reduction level
            current_summaries = next_level_summaries
            level += 1

    raise RuntimeError("Maximum hierarchical reduction levels exceeded.")



async def run_summary_pipeline(chunks, video_id, metrics):

    with metrics.measure("chunk_summarization"):
        chunk_summaries = await summarize_chunks_async(chunks,video_id)

    with metrics.measure("hierarchical_reduction"):
        final_summary = (await generate_hierarchical_summary(chunk_summaries, video_id))

    return chunk_summaries, final_summary


def generate_structured_summary(user_prompt, video_id):

    checkpoint = load_checkpoint(video_id)

    if checkpoint is None:
        raise ValueError("Checkpoint not found.")

    if checkpoint.get("structured_summary"):

        logger.info("Reusing saved structured summary")

        return VideoSummary.model_validate(
            checkpoint["structured_summary"]
        )

    response_formate = {
        "type": "json_schema",
        "json_schema": {
            "name": "video_summary",
            "strict": True,
            "schema": VIDEO_SUMMARY_JSON_SCHEMA
        }
    }

    # Get the COMPLETE Groq response object
    response = generate_response(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=2500,
        response_format=response_formate,
        return_full_response=True
    )

    
    choice = response.choices[0]

    
    if choice.finish_reason != "stop":
        raise ValueError(f"Incomplete LLM response: {choice.finish_reason}")

    
    raw_response = choice.message.content

    
    if not raw_response:
        raise ValueError("Groq returned an empty response.")

    
    try:
        parsed_data = json.loads(raw_response)

        validated_data = VideoSummary.model_validate(parsed_data)
        checkpoint["structured_summary"] = (validated_data.model_dump(mode="json"))

        checkpoint["status"] = "completed"
        checkpoint["stage"] = "completed"

        save_checkpoint(video_id, checkpoint)

        return validated_data

    except json.JSONDecodeError as error:
        logger.exception("Groq returned invalid JSON")
        raise ValueError("Unable to parse structured AI response.") from error

    except ValidationError as error:
        logger.exception("AI response failed validation")
        raise ValueError(
            "AI response did not match application schema."
        ) from error


def summarize_video(chunks, video_id):

    logger.info("Starting video summarization")

    metrics=PipelineMetrics()
    metrics.increment("total_chunks", len(chunks))

    try:
        with metrics.measure("total_pipeline"):
            chunk_summaries, final_summary = asyncio.run(run_summary_pipeline(chunks, video_id, metrics))
            #Convert consolidated summary into structured output
            structured_prompt = build_structured_summary_prompt(final_summary)

        with metrics.measure("structured_generation"):
            structured_summary = generate_structured_summary(structured_prompt, video_id)

        return {
            "final_summary": structured_summary.summary,
            "structured_summary": structured_summary.model_dump(),
            "chunk_summaries": chunk_summaries
        }
    finally:
        metrics.log_report()