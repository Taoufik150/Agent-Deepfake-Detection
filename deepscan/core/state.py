from typing import TypedDict, Optional


class MediaState(TypedDict):
    file_path: str
    media_type: Optional[str]
    status: Optional[str]
    result: Optional[str]
    metadata_result: Optional[dict]
