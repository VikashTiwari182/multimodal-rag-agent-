from pydantic import BaseModel, Field


class KeyTopic(BaseModel):

    topic: str = Field(min_length=1)

    explanation: str = Field(min_length=5)

    start_time: float = Field(ge=0)

    end_time: float = Field(ge=0)


class VideoSummary(BaseModel):

    title: str

    summary: str = Field(min_length=10)

    key_topics: list[KeyTopic]

    language: str

    difficulty_level: str


VIDEO_SUMMARY_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string"
        },
        "summary": {
            "type": "string"
        },
        "key_topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "explanation": {"type": "string"},
                    "start_time": {"type": "number"},
                    "end_time": {"type": "number"}
                },
                "required": [
                    "topic",
                    "explanation",
                    "start_time",
                    "end_time"
                ],
                "additionalProperties": False
            }
        },
        "language": {
            "type": "string"
        },
        "difficulty_level": {
            "type": "string",
            "enum": [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        }
    },
    "required": [
        "title",
        "summary",
        "key_topics",
        "language",
        "difficulty_level"
    ],
    "additionalProperties": False
}