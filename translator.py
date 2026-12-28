import os
import re

from groq import Groq


DEFAULT_MODEL = "openai/gpt-oss-120b"


class GroqTranslator:
    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.model = model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
        self.client = Groq(api_key=self.api_key) if self.api_key else None

    def translate_to_hindi(self, text: str) -> str:
        if not text or not text.strip() or self.client is None:
            return ""

        translated = self._translate_once(text, strict=False)
        if self._is_valid_translation(text, translated):
            return translated

        translated = self._translate_once(text, strict=True)
        return translated if self._is_valid_translation(text, translated) else ""

    def _translate_once(self, text: str, strict: bool) -> str:
        system_prompt = (
            "You are a translation engine.\n"
            "Translate English to Hindi.\n"
            "\n"
            "Rules:\n"
            "- NEVER answer questions.\n"
            "- NEVER provide explanations.\n"
            "- NEVER act as an assistant.\n"
            "- NEVER infer intent.\n"
            "- NEVER continue conversations.\n"
            "- NEVER summarize.\n"
            "- NEVER paraphrase.\n"
            "- NEVER improve the meaning.\n"
            "- ONLY translate the exact input text.\n"
            "- Preserve meaning exactly.\n"
            "- Preserve named entities.\n"
            "- Preserve dates, times, numbers and abbreviations.\n"
            "- Preserve sentence intent.\n"
            "- Output Hindi only.\n"
            "- Output translation only.\n"
            "- No markdown.\n"
            "- No quotes.\n"
            "- No extra words.\n"
            "\n"
            "Few-shot examples:\n"
            "Input: What are you doing?\n"
            "Output: तुम क्या कर रहे हो?\n\n"
            "Input: Can we move the meeting to 5 PM tomorrow?\n"
            "Output: क्या हम मीटिंग को कल शाम 5 बजे कर सकते हैं?\n\n"
            "Input: Google Meet starts at 5 PM.\n"
            "Output: Google Meet शाम 5 बजे शुरू होता है।\n"
        )

        user_prompt = text
        if strict:
            user_prompt = (
                "Translate the following text exactly and only translate it.\n"
                "Do not answer, explain, summarize, or add anything.\n"
                f"Input: {text}"
            )

        options = {}
        if "gpt-oss" in self.model:
            # Keep latency low and leave the reasoning out of the reply.
            options = {"reasoning_effort": "low", "include_reasoning": False}

        response = self.client.chat.completions.create(
            model=self.model,
            **options,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip()

    def _is_valid_translation(self, source_text: str, translated_text: str) -> bool:
        if not translated_text:
            return False

        if self._looks_like_chat_response(source_text, translated_text):
            return False

        if self._is_much_longer(source_text, translated_text):
            return False

        return True

    def _looks_like_chat_response(self, source_text: str, translated_text: str) -> bool:
        # The model talking about the task instead of doing it. These phrases are
        # fine when the speaker was actually talking about translation or languages.
        if re.search(r"translat|hindi|english", source_text, re.IGNORECASE):
            return False
        patterns = ("अनुवाद कर", "अंग्रेजी से हिंदी", "अंग्रेज़ी से हिंदी")
        return any(pattern in translated_text for pattern in patterns)

    def _is_much_longer(self, source_text: str, translated_text: str) -> bool:
        # A long output usually means the model answered or explained.
        return len(translated_text.split()) > max(2, len(source_text.split()) + 6)
