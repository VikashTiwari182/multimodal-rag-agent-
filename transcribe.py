import whisper

model=None

def load_model():

    global model

    if(model is None):
        print("Loading model...")

        model=whisper.load_model("small")
        print("Whisper Model loaded Successfully")

    return model

def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)

    return f"{hours:02}:{minutes:02}:{seconds:02}"

def transcribe_chunk(chunk_path, translate=False, offset=0):

    model = load_model()
    task = "translate" if translate else "transcribe"

    print("Transcribing Audio chunk....")
    result = model.transcribe(chunk_path, task=task)

    segments=[]
    i=0
    for segment in result["segments"]:
        start = segment["start"] + offset
        end = segment["end"] + offset

        segments.append({
            "start": start,
            "end": end,
            "text": segment["text"].strip()
        })

    return {
        "language": result["language"],
        "segments": segments
    }


def transcribeAll(chunks, translate=False):
    all_segments = []
    language = None

    for i, chunk in enumerate(chunks):

        offset = i * 300

        result = transcribe_chunk(chunk, translate, offset)

        if language is None:
            language = result["language"]

        all_segments.extend(result["segments"])

    return {
        "language": language,
        "segments": all_segments
    }

