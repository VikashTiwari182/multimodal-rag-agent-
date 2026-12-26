import asyncio
import time

import logging

logger = logging.getLogger(__name__)


class AsyncRateLimiter:

    def __init__(self, requests_per_minute, tokens_per_minute, request_burst=2, token_burst=None):

        if requests_per_minute <= 0:
            raise ValueError("RPM must be positive.")

        if tokens_per_minute <= 0:
            raise ValueError("TPM must be positive.")

        self.request_capacity = min(request_burst,requests_per_minute)

        self.token_capacity = min(token_burst,tokens_per_minute) if token_burst is not None else tokens_per_minute

        if self.request_capacity < 1:
            raise ValueError("Request burst must be at least 1.")

        if self.token_capacity <= 0:
            raise ValueError("Token burst must be positive.")

        self.request_rate = requests_per_minute / 60
        self.token_rate = tokens_per_minute / 60

        self.request_tokens = self.request_capacity
        self.available_tokens = self.token_capacity

        self.last_refill = time.monotonic()

        self.lock = asyncio.Lock()

    def refill_tokens(self):

        now = time.monotonic()

        elapsed = now - self.last_refill

        self.request_tokens = min(
            self.request_capacity,
            self.request_tokens + elapsed * self.request_rate
        )

        self.available_tokens = min(
            self.token_capacity,
            self.available_tokens + elapsed * self.token_rate
        )

        self.last_refill = now

    async def acquire(self, estimated_tokens):

        if estimated_tokens <= 0:
            raise ValueError("Estimated tokens must be positive.")

        if estimated_tokens > self.token_capacity:
            raise ValueError("Request exceeds token bucket capacity. " "Reduce prompt or output token budget.")

        while True:

            async with self.lock:

                self.refill_tokens()

                request_ready = self.request_tokens >= 1
                token_ready = (self.available_tokens >= estimated_tokens)

                if request_ready and token_ready:
                    self.request_tokens -= 1
                    self.available_tokens -= estimated_tokens
                    return

                request_wait = max(0, (1 - self.request_tokens)/self.request_rate)
                token_wait = max(0, (estimated_tokens - self.available_tokens)/self.token_rate)
                wait_time = max(request_wait, token_wait)

            logger.info(
                "Rate limiter waiting %.2f seconds "
                "| Available requests: %.2f "
                "| Available tokens: %.2f "
                "| Required tokens: %s",
                wait_time,
                self.request_tokens,
                self.available_tokens,
                estimated_tokens
            )
            await asyncio.sleep(wait_time)