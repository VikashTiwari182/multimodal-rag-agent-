
import os
import tiktoken
from dotenv import load_dotenv

load_dotenv()


ENCODING_NAME = os.getenv("TOKENIZER_ENCODING","o200k_base")

encoding = tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text):
    """
    Count tokens in a text string.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    return len(encoding.encode(text))


def count_chat_tokens(system_prompt, user_prompt):
    total_tokens = (count_tokens(system_prompt) + count_tokens(user_prompt))

    # Reserve room for message formatting.
    total_tokens += 32

    return total_tokens
