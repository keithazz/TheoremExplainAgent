import os
from dotenv import load_dotenv

from src.config.feature_flags import use_paper_embeddings, PAPER_EMBEDDING_MODEL

# Load environment variables from .env file
load_dotenv()


def _default_embedding_model() -> str:
    """Resolve the default embedding model.

    Precedence:
        1. TEA_EMBEDDING_MODEL env var (explicit override, e.g. a local
           LM Studio embedding model: "lm_studio/text-embedding-nomic-embed-text-v1.5")
        2. TEA_PAPER_EMBEDDINGS=1 -> the paper's model (vertex_ai/text-embedding-005)
        3. Repo default (azure/text-embedding-3-large)
    """
    explicit = os.getenv("TEA_EMBEDDING_MODEL")
    if explicit:
        return explicit
    if use_paper_embeddings():
        return PAPER_EMBEDDING_MODEL
    return "azure/text-embedding-3-large"


class Config:
    OUTPUT_DIR = "output"
    THEOREMS_PATH = os.path.join("data", "easy_20.json")
    CONTEXT_LEARNING_PATH = "data/context_learning"
    CHROMA_DB_PATH = "data/rag/chroma_db"
    MANIM_DOCS_PATH = "data/rag/manim_docs"
    EMBEDDING_MODEL = _default_embedding_model()
    
    # Kokoro TTS configurations
    KOKORO_MODEL_PATH = os.getenv('KOKORO_MODEL_PATH')
    KOKORO_VOICES_PATH = os.getenv('KOKORO_VOICES_PATH')
    KOKORO_DEFAULT_VOICE = os.getenv('KOKORO_DEFAULT_VOICE')
    KOKORO_DEFAULT_SPEED = float(os.getenv('KOKORO_DEFAULT_SPEED', '1.0'))
    KOKORO_DEFAULT_LANG = os.getenv('KOKORO_DEFAULT_LANG') 