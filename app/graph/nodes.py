from app.graph.state import MediaState


def classify_media(state: MediaState):

    file_path = state["file_path"]

    extension = file_path.lower().split(".")[-1]

    image_extensions = ["jpg", "jpeg", "png", "webp"]

    video_extensions = ["mp4", "avi", "mov", "mkv"]

    audio_extensions = ["mp3", "wav", "ogg", "flac"]

    if extension in image_extensions:

        media_type = "IMAGE"

    elif extension in video_extensions:

        media_type = "VIDEO"

    elif extension in audio_extensions:

        media_type = "AUDIO"

    else:

        media_type = "UNKNOWN"

    return {
        "media_type": media_type,
        "status": "MEDIA_CLASSIFIED"
    }
