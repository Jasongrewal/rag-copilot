import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LLMResponse:
  text: str


def has_openai_key() -> bool:
  return bool(os.environ.get("OPENAI_API_KEY"))


def chat_with_openai(prompt: str, *, model: str = "gpt-4o-mini") -> LLMResponse:
  # Optional dependency: openai
  try:
    from openai import OpenAI  # type: ignore
  except Exception as e:
    raise RuntimeError("Missing dependency 'openai'. Install it and set OPENAI_API_KEY.") from e

  client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
  resp = client.chat.completions.create(
    model=model,
    messages=[
      {"role": "system", "content": "You are a careful assistant. Answer ONLY using the provided context. Always include citations like [doc#pX]."},
      {"role": "user", "content": prompt},
    ],
    temperature=0.2,
  )
  content = resp.choices[0].message.content or ""
  return LLMResponse(text=content.strip())
