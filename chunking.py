
from llm.tokenizer import count_tokens

def chunk_transcript(segments, chunk_size=800, overlap=100):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")


    if not segments:
        return []

    segment_tokens=[count_tokens(segment["text"]) for segment in segments]

    chunks = []
    start_idx = 0

    while start_idx<len(segments):
        end_idx = start_idx
        current_tokens = 0

         # Collect segments until chunk limit is reached
        while end_idx < len(segments):
            next_tokens = segment_tokens[end_idx]

            if current_tokens + next_tokens > chunk_size and end_idx > start_idx:
                break

            current_tokens += next_tokens
            end_idx += 1

        selected_segments = segments[start_idx:end_idx]

        text = " ".join( segment["text"].strip() for segment in selected_segments)

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "start": selected_segments[0]["start"],
            "end": selected_segments[-1]["end"],
            "text": text,
            "token_count": count_tokens(text)
        })

        #stoping when all segements processed
        if end_idx >= len(segments):
            break

        # Move backwards to create overlap
        next_start = end_idx
        overlap_tokens = 0

        while next_start > start_idx and overlap_tokens < overlap:
            next_start -= 1
            overlap_tokens += segment_tokens[next_start]

        # Ensure the loop always makes progress
        start_idx = max(start_idx + 1, next_start)
        
    return chunks
