import json
import re
from typing import List, Dict, Any, Union, Optional
import io
import os
import base64
from PIL import Image
import mimetypes
import litellm
from litellm import completion, completion_cost
from dotenv import load_dotenv

from src.config.feature_flags import llm_transport_max_retries

load_dotenv()

# Providers that speak the OpenAI chat-completions dialect for multimodal
# content (image_url blocks). LM Studio and OpenRouter both proxy the OpenAI
# format, so vision-capable local models (e.g. Qwen2.5-VL in LM Studio with an
# mmproj file) and OpenRouter-hosted models receive images the same way GPT
# models do.
_OPENAI_COMPATIBLE_PREFIXES = (
    "openai/",
    "azure/",
    "lm_studio/",
    "openrouter/",
    "hosted_vllm/",
    "ollama/",
)

# Matches OpenAI reasoning ("o-series") models regardless of routing:
#   o3-mini, o1, openai/o3-mini, azure/o3-mini, openrouter/openai/o3-mini
_O_SERIES_PATTERN = re.compile(r"^(?:(?:openrouter/)?(?:openai/|azure/))?o\d+(?:[-_].*)?$")


def _is_o_series_model(model_name: str) -> bool:
    """Return True for OpenAI o-series reasoning models (o1/o3/o4...)."""
    return bool(_O_SERIES_PATTERN.match(model_name))


def _is_openai_compatible(model_name: str) -> bool:
    """True if the provider uses OpenAI-style multimodal message formatting."""
    return model_name.startswith(_OPENAI_COMPATIBLE_PREFIXES) or "gpt" in model_name


class LiteLLMWrapper:
    """Wrapper for LiteLLM to support multiple models and logging.

    Supported model name examples:
        gpt-4o, azure/gpt-4o, openai/o3-mini
        gemini/gemini-2.0-flash-001, vertex_ai/gemini-1.5-pro-002
        bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0
        lm_studio/qwen2.5-coder-32b-instruct   (local, via LM_STUDIO_API_BASE)
        openrouter/openai/o3-mini              (via OPENROUTER_API_KEY)
    """

    def __init__(
        self,
        model_name: str = "gpt-4-vision-preview",
        temperature: float = 0.7,
        print_cost: bool = False,
        verbose: bool = False,
        use_langfuse: bool = True,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize the LiteLLM wrapper

        Args:
            model_name: Name of the model to use (e.g. "azure/gpt-4", "vertex_ai/gemini-pro",
                "lm_studio/<model-id>", "openrouter/<vendor>/<model-id>")
            temperature: Temperature for completion
            print_cost: Whether to print the cost of the completion
            verbose: Whether to print verbose output
            use_langfuse: Whether to enable Langfuse logging
            api_base: Optional explicit API base URL. If not provided, provider
                defaults apply (LM Studio reads LM_STUDIO_API_BASE, OpenRouter
                reads OPENROUTER_API_BASE / its public endpoint).
            api_key: Optional explicit API key. If not provided, provider
                defaults apply (LM_STUDIO_API_KEY, OPENROUTER_API_KEY, ...).
        """
        self.model_name = model_name
        self.temperature = temperature
        self.print_cost = print_cost
        self.verbose = verbose
        self.accumulated_cost = 0
        self.api_base = api_base
        self.api_key = api_key

        # LM Studio's OpenAI-compatible server requires *some* API key header;
        # default one if the user hasn't set it so requests don't 401.
        if self.model_name.startswith("lm_studio/") and not os.getenv("LM_STUDIO_API_KEY"):
            os.environ.setdefault("LM_STUDIO_API_KEY", "lm-studio")

        if self.verbose:
            os.environ['LITELLM_LOG'] = 'DEBUG'

        # Set langfuse callback only if enabled
        if use_langfuse:
            litellm.success_callback = ["langfuse"]
            litellm.failure_callback = ["langfuse"]

    def _encode_file(self, file_path: Union[str, Image.Image]) -> str:
        """
        Encode local file or PIL Image to base64 string

        Args:
            file_path: Path to local file or PIL Image object

        Returns:
            Base64 encoded file string
        """
        if isinstance(file_path, Image.Image):
            buffered = io.BytesIO()
            file_path.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
        else:
            with open(file_path, "rb") as file:
                return base64.b64encode(file.read()).decode("utf-8")

    def _get_mime_type(self, file_path: str) -> str:
        """
        Get the MIME type of a file based on its extension

        Args:
            file_path: Path to the file

        Returns:
            MIME type as a string (e.g., "image/jpeg", "audio/mp3")
        """
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type is None:
            raise ValueError(f"Unsupported file type: {file_path}")
        return mime_type

    def _format_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert TEA-style messages into LiteLLM/OpenAI chat messages."""
        formatted_messages = []
        for msg in messages:
            if msg["type"] == "text":
                formatted_messages.append({
                    "role": "user",
                    "content": [{"type": "text", "text": msg["content"]}]
                })
            elif msg["type"] in ["image", "audio", "video"]:
                # Check if content is a local file path or PIL Image
                if isinstance(msg["content"], Image.Image) or os.path.isfile(msg["content"]):
                    try:
                        if isinstance(msg["content"], Image.Image):
                            mime_type = "image/png"
                        else:
                            mime_type = self._get_mime_type(msg["content"])
                        base64_data = self._encode_file(msg["content"])
                        data_url = f"data:{mime_type};base64,{base64_data}"
                    except ValueError as e:
                        print(f"Error processing file {msg['content']}: {e}")
                        continue
                else:
                    data_url = msg["content"]

                # Append the formatted message based on the model/provider
                if "gemini" in self.model_name:
                    formatted_messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": data_url
                            }
                        ]
                    })
                elif _is_openai_compatible(self.model_name):
                    # OpenAI-compatible providers (OpenAI, Azure, LM Studio,
                    # OpenRouter, ...) accept images only.
                    if msg["type"] == "image":
                        formatted_messages.append({
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": data_url,
                                        "detail": "high"
                                    }
                                }
                            ]
                        })
                    else:
                        raise ValueError(
                            f"For OpenAI-compatible provider ({self.model_name}), "
                            "only text and image inputs are supported"
                        )
                else:
                    raise ValueError(
                        f"Multimodal input is not supported for model {self.model_name}. "
                        "Use a Gemini model or an OpenAI-compatible provider "
                        "(gpt-*, openai/, azure/, lm_studio/, openrouter/)."
                    )
        return formatted_messages

    def _completion_kwargs(self) -> Dict[str, Any]:
        """Provider/routing kwargs shared by all completion calls."""
        kwargs: Dict[str, Any] = {
            "max_retries": llm_transport_max_retries(),
        }
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        return kwargs

    def __call__(self, messages: List[Dict[str, Any]], metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Process messages and return completion

        Args:
            messages: List of message dictionaries with 'type' and 'content' keys
            metadata: Optional metadata to pass to litellm completion, e.g. for Langfuse tracking

        Returns:
            Generated text response
        """
        if metadata is None:
            print("No metadata provided, using empty metadata")
            metadata = {}
        metadata["trace_name"] = f"litellm-completion-{self.model_name}"
        # Convert messages to LiteLLM format
        formatted_messages = self._format_messages(messages)

        try:
            # OpenAI o-series models reject a temperature parameter; run them
            # with reasoning_effort="medium" (matches the paper's
            # "o3-mini (medium)" configuration). Applies to direct OpenAI,
            # Azure, and OpenRouter routing of o-series models.
            if _is_o_series_model(self.model_name):
                self.temperature = None
                self.reasoning_effort = "medium"
                response = completion(
                    model=self.model_name,
                    messages=formatted_messages,
                    temperature=self.temperature,
                    reasoning_effort=self.reasoning_effort,
                    metadata=metadata,
                    **self._completion_kwargs()
                )
            else:
                response = completion(
                    model=self.model_name,
                    messages=formatted_messages,
                    temperature=self.temperature,
                    metadata=metadata,
                    **self._completion_kwargs()
                )
            if self.print_cost:
                # Cost lookup fails for models LiteLLM doesn't know prices for
                # (e.g. anything served from LM Studio). Treat those as $0.
                try:
                    cost = completion_cost(completion_response=response)
                except Exception:
                    cost = 0.0
                self.accumulated_cost += cost
                print(f"Accumulated Cost: ${self.accumulated_cost:.10f}")

            content = response.choices[0].message.content
            if content is None:
                print(f"Got null response from model. Full response: {response}")
            return content

        except Exception as e:
            print(f"Error in model completion: {e}")
            return str(e)

if __name__ == "__main__":
    pass
