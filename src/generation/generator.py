import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.generation.prompt import SYSTEM_INSTRUCTION, build_user_prompt

load_dotenv()


class TaxGenerator:
    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str = "gemini-3.8-flash",
        temperature: float = 0.0,
    ):
        self.client = client or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, query: str, retrieved_chunks: list[dict]) -> str:
        user_prompt = build_user_prompt(query, retrieved_chunks)
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=self.temperature,
                ),
            )

            return response.text or ""
        except Exception as e:  # noqa: BLE001
            print(f"[GenAI Error]: {e}")
            return ""
