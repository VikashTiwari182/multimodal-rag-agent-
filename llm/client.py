
import os
import time
import random
import logging

from dotenv import load_dotenv
from groq import (Groq, APIConnectionError, APITimeoutError,APIStatusError)

from llm.tokenizer import count_chat_tokens



load_dotenv()

logger = logging.getLogger(__name__)

API_KEY = os.getenv("GROQ_API_KEY")

MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not API_KEY:
    raise ValueError("GROQ_API_KEY is missing!")

# Disable SDK retries because we implement our own.
client = Groq(api_key=API_KEY, timeout=45.0, max_retries=0)

MAX_ATTEMPTS = 4
INITIAL_DELAY = 1
MAX_DELAY = 20

RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 498}


def get_retry_after(error):
    """
    Read Groq's Retry-After response header.
    """

    response = getattr(error, "response", None)

    if response is None:
        return None

    retry_after = response.headers.get("retry-after")

    if retry_after is None:
        return None

    try:
        return max(0, float(retry_after))
    except (ValueError, TypeError):
        return None


def calculate_delay(attempt):
    """
    Calculate exponential backoff with full jitter.
    """

    exponential_delay = min(MAX_DELAY, INITIAL_DELAY * (2 ** attempt))

    return random.uniform(0, exponential_delay)


MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "131072"))
CONTEXT_SAFETY_MARGIN = 256

def generate_response(system_prompt, user_prompt, temperature=0.2, max_tokens=2000,  response_format=None, return_full_response=False):
    """
    Generate an LLM response with retry handling.
    """

    prompt_tokens = count_chat_tokens(system_prompt, user_prompt)
    total_estimated_tokens = (prompt_tokens + max_tokens + CONTEXT_SAFETY_MARGIN)

    if total_estimated_tokens > MAX_CONTEXT_TOKENS:
        raise ValueError(
            "Request exceeds the configured context budget. "
            f"Estimated tokens: {total_estimated_tokens}, "
            f"Maximum: {MAX_CONTEXT_TOKENS}"
        )

    for attempt in range(MAX_ATTEMPTS):

        try:

            logger.info(
                "Sending Groq request. Attempt %s/%s",
                attempt + 1,
                MAX_ATTEMPTS
            )

            request_args = {
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                "temperature": temperature,
                "max_tokens": max_tokens
            }

            if response_format is not None:
                request_args["response_formate"]=response_format

            response = client.chat.completions.create(**request_args)

            logger.info("Groq request successful")

            if response.usage:
                logger.info(
                    "Actual token usage | input: %s | output: %s | total: %s",
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                    response.usage.total_tokens
                )

            if return_full_response:
                return response

            return response.choices[0].message.content

        except APIStatusError as error:

            status_code = error.status_code

            if status_code not in RETRYABLE_STATUS_CODES:
                logger.error(
                    "Non-retryable Groq error: HTTP %s",
                    status_code
                )
                raise

            if attempt == MAX_ATTEMPTS - 1:
                logger.exception(
                    "Groq request failed after maximum attempts"
                )
                raise

            # Respect Retry-After when provided
            delay = get_retry_after(error)

            if delay is None:
                delay = calculate_delay(attempt)

            logger.warning(
                "Groq returned HTTP %s. Retrying in %.2f seconds",
                status_code,
                delay
            )

            time.sleep(delay)

        except (APIConnectionError, APITimeoutError):

            if attempt == MAX_ATTEMPTS - 1:
                logger.exception(
                    "Groq connection failed after maximum attempts"
                )
                raise

            delay = calculate_delay(attempt)

            logger.warning(
                "Groq connection problem. Retrying in %.2f seconds",
                delay
            )

            time.sleep(delay)

    raise RuntimeError("Groq request failed unexpectedly.")
