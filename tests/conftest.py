"""Pytest configuration for TheoremExplainAgent tests.

Adds the repo root to sys.path so tests can be run from anywhere with
`pytest tests/`, and stubs heavy optional third-party modules that some
modules import at top level but that the tests never actually exercise
(Google GenAI / Vertex SDKs). If the real packages are installed they are
used as-is.
"""

import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _stub_module(name: str, **attrs):
    """Insert a stub module into sys.modules if the real one is unavailable."""
    try:
        __import__(name)
        return
    except Exception:
        pass
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod


# mllm_tools.utils imports these at module scope; only GeminiWrapper /
# VertexAIWrapper construction actually needs them, which tests never do.
_stub_module("google")
_stub_module("google.generativeai", configure=lambda **kw: None, GenerativeModel=object)
_stub_module("vertexai", init=lambda **kw: None)
_stub_module(
    "vertexai.generative_models",
    GenerativeModel=object,
    Part=object,
)
_stub_module("google.auth", default=lambda *a, **kw: (None, None))
_stub_module("google.auth.transport")
_stub_module("google.auth.transport.requests")
