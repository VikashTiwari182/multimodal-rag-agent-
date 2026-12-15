
from llm.summarizer import group_summaries_by_tokens
from llm.prompts import (
    SYSTEM_PROMPT,
    build_group_summary_prompt
)
from llm.tokenizer import count_chat_tokens

# Generate sample summaries without calling Groq
summaries = []

for i in range(1, 31):
    summaries.append({
        "chunk_id": i,
        "start": (i - 1) * 300,
        "end": i * 300,
        "summary": (
            f"Chunk {i}: This section explains "
            "machine learning concepts, algorithms, "
            "training data, model evaluation and "
            "important examples. "
        ) * 8
    })

groups = group_summaries_by_tokens(summaries)

print("Total summaries:", len(summaries))
print("Total groups:", len(groups))

for i, group in enumerate(groups, start=1):

    prompt = build_group_summary_prompt(group)

    tokens = count_chat_tokens(
        SYSTEM_PROMPT,
        prompt
    )

    print(
        f"Group {i}: "
        f"{len(group)} summaries, "
        f"{tokens} estimated tokens"
    )

    assert tokens <= 6000

print("\nAll groups passed token-budget validation!")
