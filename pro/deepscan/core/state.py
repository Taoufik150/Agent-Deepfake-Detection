from typing import TypedDict, Optional


class MediaState(TypedDict):
    file_path: str
    media_type: Optional[str]
    status: Optional[str]
    result: Optional[str]
    metadata_result: Optional[dict]
    noise_result: Optional[dict]
    ela_result: Optional[dict]
    frequency_result: Optional[dict]
    statistical_result: Optional[dict]
    bitplanes_result: Optional[dict]
    classifier_result: Optional[dict]
    supervisor_result: Optional[dict]
    fusion_result: Optional[dict]
    human_result: Optional[dict]
    report_path: Optional[str]
