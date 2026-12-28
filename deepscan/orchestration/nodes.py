from pathlib import Path

from deepscan.core.state import MediaState
from deepscan.agents.supervisor import supervisor_agent
from deepscan.agents.metadata_agent import metadata_agent
from deepscan.agents.noise_agent import noise_agent
from deepscan.agents.ela_agent import ela_agent
from deepscan.agents.frequency_agent import frequency_agent


def reception_node(state: MediaState):
    file_path = Path(state["file_path"])

    if not file_path.exists():
        return {
            "status": "ERROR",
            "result": "Fichier introuvable"
        }

    return {
        "status": "RECEIVED",
        "result": "Image reçue avec succès"
    }


def classification_node(state: MediaState):
    extension = Path(state["file_path"]).suffix.lower()

    image_extensions = [".jpg", ".jpeg", ".png", ".webp"]

    if extension in image_extensions:
        return {"media_type": "IMAGE"}

    return {"media_type": "UNSUPPORTED"}


def metadata_node(state: MediaState):
    return metadata_agent(state)


def noise_node(state: MediaState):
    return noise_agent(state)


def ela_node(state: MediaState):
    return ela_agent(state)


def frequency_node(state: MediaState):
    return frequency_agent(state)
def supervisor_node(state: MediaState):
    return supervisor_agent(state)
