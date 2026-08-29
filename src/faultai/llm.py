import os

import requests
import torch
from openai import OpenAI

DEFAULT_SYSTEM_PROMPT = (
    "You are an industrial equipment expert. Based on the provided expert experience, "
    "strictly output a structured diagnostic conclusion."
)
CONCISE_SYSTEM_PROMPT = "You are an industrial equipment expert, output conclusions only"


class OllamaLLM:
    """Local reasoning model served by Ollama (e.g. deepseek-r1:7b).

    ``generate`` returns a tuple ``(answer, think_process)`` so that the
    ``<think>...</think>`` chain-of-thought block can be rendered separately.
    """

    def __init__(
        self,
        url: str = "http://localhost:11434/api/chat",
        model_name: str = "deepseek-r1:7b",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.url = url
        self.model_name = model_name
        self.system_prompt = system_prompt

    def generate(self, prompt):
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": 0.1,
                "num_predict": 600,
            },
            "stream": False,
        }

        try:
            response = requests.post(self.url, json=payload, timeout=90)
            if response.status_code == 200:
                raw_content = response.json()["message"]["content"]
                if "<think>" in raw_content and "</think>" in raw_content:
                    parts = raw_content.split("</think>")
                    think_process = parts[0].replace("<think>", "").strip()
                    final_answer = parts[1].strip()
                    return final_answer, think_process
                return raw_content, None
            return f"Local model response failed, error code: {response.status_code}", None
        except Exception as e:
            return f"Unable to connect to the local LLM service. Error: {str(e)}", None


class DeepSeekCloudLLM:
    """Cloud DeepSeek chat completion through the OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-v4-flash",
        system_prompt: str = CONCISE_SYSTEM_PROMPT,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.client = OpenAI(api_key=self.api_key, base_url=base_url)
        self.model = model
        self.system_prompt = system_prompt

    def generate(self, prompt):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=4000,
                stream=False,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"DeepSeek API call failed, check the API_KEY configuration. Error: {str(e)}"


class TransformersLLM:
    """Local generative model loaded through the transformers library."""

    def __init__(
        self,
        model_name: str,
        device=None,
        torch_dtype=None,
        system_prompt: str = CONCISE_SYSTEM_PROMPT,
        max_new_tokens: int = 200,
        temperature: float = 0.1,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(device)

    def generate(self, prompt):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=False,
            )

        return self.tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]):],
            skip_special_tokens=True,
        ).strip()


def qwen_local_llm(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    device=None,
    system_prompt: str = CONCISE_SYSTEM_PROMPT,
    max_new_tokens: int = 200,
):
    """Convenience factory for a Qwen model running in full float32 precision."""
    return TransformersLLM(
        model_name,
        device=device,
        torch_dtype=torch.float32,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
    )


def deepseek_v3_local_llm(
    model_name: str = "deepseek-ai/DeepSeek-V3",
    device=None,
):
    """Convenience factory for DeepSeek-V3 running in bfloat16 precision."""
    return TransformersLLM(
        model_name,
        device=device,
        torch_dtype=torch.bfloat16,
    )
