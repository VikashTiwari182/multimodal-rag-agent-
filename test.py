
from llm.summarizer import summarize_video

# Sample transcript chunks
chunks = [
    {
        "chunk_id": 1,
        "start": 0,
        "end": 300,
        "text": """
        Machine learning is a branch of artificial
        intelligence. It allows computers to learn
        patterns from data without explicit programming.

        There are three major types:
        supervised learning, unsupervised learning
        and reinforcement learning.
        """
    },
    {
        "chunk_id": 2,
        "start": 300,
        "end": 600,
        "text": """
        Supervised learning uses labeled datasets.

        Classification predicts categories,
        such as spam or not spam.

        Regression predicts continuous values,
        such as house prices.
        """
    }
]

result = summarize_video(chunks)

print("\nFINAL VIDEO SUMMARY")
print(result["final_summary"])

print("\nINDIVIDUAL CHUNK SUMMARIES")

for item in result["chunk_summaries"]:
    print(f"\nChunk {item['chunk_id']}")
    print(item["summary"])
