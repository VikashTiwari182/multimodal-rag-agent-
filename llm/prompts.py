
SYSTEM_PROMPT = """
You are an intelligent AI Video Assistant.

Your job is to understand video transcripts
and generate accurate, useful information.

Rules:
1. Use simple and understandable language.
2. Never invent facts or information.
3. Only use information available in the transcript.
4. Avoid unnecessary repetition.
5. Preserve important technical terms.
6. Maintain the original meaning.
"""


def build_chunk_summary_prompt(chunk):

    return f"""
Summarize the following part of a video transcript.

Requirements:
- Identify the main topic.
- Explain important concepts.
- Include important definitions and examples.
- Preserve important information.
- Keep the summary concise.
- Include timestamps when relevant.
- Do not add external information.

Transcript time range:
{chunk['start']} to {chunk['end']}

Transcript:
{chunk['text']}

Generate the summary now.
"""


def build_group_summary_prompt(group_summaries):

    summaries_text = "\n\n".join(
        [
            f"Section {item['chunk_id']} "
            f"({item['start']} - {item['end']}):\n"
            f"{item['summary']}"
            for item in group_summaries
        ]
    )

    return f"""
Combine the following section summaries into
one detailed intermediate summary.

Requirements:
- Preserve all important concepts and facts.
- Maintain the chronological order of topics.
- Combine related ideas.
- Remove unnecessary repetition.
- Preserve technical terms and examples.
- Do not introduce external information.
- Do not remove important details merely to make
  the summary shorter.

Section summaries:

{summaries_text}

Generate the intermediate summary.
"""



def build_final_summary_prompt(chunk_summaries):

    summaries_text = "\n\n".join(
        [
            f"Chunk {item['chunk_id']} "
            f"({item['start']} - {item['end']}):\n"
            f"{item['summary']}"
            for item in chunk_summaries
        ]
    )

    return f"""
Create a complete summary of the entire video.

Use the following individual chunk summaries.

Requirements:
- Combine related concepts.
- Remove repeated information.
- Maintain the original sequence of topics.
- Include the most important concepts.
- Make the summary easy to understand.
- Do not introduce unsupported information.

Chunk summaries:

{summaries_text}

Generate the final video summary.
"""


def build_key_points_prompt(transcript):

    return f"""
Extract the most important key points from this video transcript.

Requirements:
- Use bullet points.
- Focus on important concepts and facts.
- Keep each point concise.
- Avoid repeated points.
- Do not add external information.

Transcript:

{transcript}

Generate the key points.
"""


def build_structured_summary_prompt(final_summary):

    return f"""
Convert the following consolidated video summary
into the required structured JSON format.

Requirements:
- Provide a meaningful video title.
- Extract important topics.
- Explain each topic.
- Maintain the original meaning.
- Do not invent information.
- Do not invent precise timestamps.
- Use Beginner, Intermediate or Advanced
  for difficulty_level.

Consolidated video summary:

{final_summary}
"""
