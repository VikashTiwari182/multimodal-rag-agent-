import os
import asyncio
import random
import logging

from dotenv import load_dotenv

from groq import (AsyncGroq, APIConnectionError,APITimeoutError, APIStatusError)
from llm.tokenizer import count_chat_tokens

load_dotenv()

logger = logging.getLogger(__name__)

API_KEY = os.getenv("GROQ_API_KEY")

MODEL = os.getenv("GROQ_MODEL","openai/gpt-oss-120b")



MAX_ATTEMPTS = 4
INITIAL_DELAY = 1
MAX_DELAY = 20

RETRYABLE_STATUS_CODES = {408, 409, 429, 498,500, 502, 503, 504}

def create_async_client():
    return AsyncGroq(
        api_key=API_KEY,
        timeout=45.0,
        max_retries=0
    )


def calculate_delay(attempt):

    exponential_delay = min(MAX_DELAY,INITIAL_DELAY * (2 ** attempt))
    return random.uniform(0, exponential_delay)


def get_retry_after(error):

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

async def generate_response_async(client, system_prompt, user_prompt, temperature=0.2, max_tokens=2000, response_format=None, return_full_response=False,  rate_limiter=None):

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
        request_args["response_format"] = response_format

    estimated_tokens = (count_chat_tokens(system_prompt, user_prompt)+ max_tokens)

    for attempt in range(MAX_ATTEMPTS):

        if rate_limiter is not None:
            logger.info("Estimated=%s | max_tokens=%s | capacity=%s", estimated_tokens, max_tokens, rate_limiter.token_capacity)
            await rate_limiter.acquire(estimated_tokens)
        try:
            logger.info("Async Groq request. Attempt %s/%s",attempt + 1,MAX_ATTEMPTS)
            

            response = await client.chat.completions.create(**request_args)

            logger.info("Async Groq request successful")

            if response.usage:

                logger.info(
                    "Token usage | Input: %s | Output: %s | Total: %s",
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
                raise

            if attempt == MAX_ATTEMPTS - 1:
                logger.exception("Maximum async retry attempts reached")
                raise

            delay = get_retry_after(error)

            if delay is None:
                delay = calculate_delay(attempt)

            logger.warning("Groq HTTP %s. Retrying in %.2f seconds", status_code, delay)
            await asyncio.sleep(delay)

        except (APIConnectionError, APITimeoutError):

            if attempt == MAX_ATTEMPTS - 1:
                logger.exception("Async Groq connection failed")
                raise

            delay = calculate_delay(attempt)

            logger.warning(
                "Connection issue. Retrying in %.2f seconds",
                delay
            )

            await asyncio.sleep(delay)

    raise RuntimeError("Async Groq request failed.")