import sys
import threading
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The client imports PyAudio at module level; the tests never open a microphone.
sys.modules.setdefault("pyaudio", types.SimpleNamespace(PyAudio=object, paInt16=8))

import client
from translator import GroqTranslator


def translator_returning(*replies):
    queue = list(replies)

    def create(**_):
        message = types.SimpleNamespace(content=queue.pop(0) if len(queue) > 1 else queue[0])
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    translator = GroqTranslator(api_key="test")
    translator.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    return translator


@pytest.mark.parametrize(
    "english, hindi",
    [
        ("I am going home.", "मैं घर जा रहा हूँ।"),
        ("How are you doing?", "आप कैसे हैं?"),
        ("Nice meeting you.", "आपसे मिलकर अच्छा लगा।"),
        ("Search it on Google.", "इसे गूगल पर खोजें।"),
        ("I am translating the report.", "मैं रिपोर्ट का अनुवाद कर रहा हूँ।"),
    ],
)
def test_valid_translations_are_kept(english, hindi):
    assert translator_returning(hindi).translate_to_hindi(english) == hindi


@pytest.mark.parametrize(
    "reply",
    [
        "मैं अंग्रेजी से हिंदी में अनुवाद कर सकता हूँ।",
        "यह एक बहुत लंबा जवाब है जो सवाल का उत्तर देता है और बहुत कुछ समझाता है",
    ],
)
def test_assistant_replies_are_dropped(reply):
    assert translator_returning(reply).translate_to_hindi("What?") == ""


def test_longer_sentence_is_not_a_duplicate_of_its_start(monkeypatch):
    monkeypatch.setattr(client, "LAST_TRANSLATED_TEXT", "No.")
    monkeypatch.setattr(client, "LAST_TRANSLATION_TIME", client.time.time())
    assert not client.is_duplicate("Nobody came to the office.")
    assert client.is_duplicate("no")


def test_worker_survives_a_failed_request():
    spoken = []

    class Flaky:
        calls = 0

        def translate_to_hindi(self, text):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("network down")
            return "नमस्ते"

    tts = types.SimpleNamespace(speak=spoken.append)
    for item in ("Hello.", "Hello again.", None):
        client.TRANSLATION_QUEUE.put(item)
    worker = threading.Thread(target=client.translate_worker, args=(Flaky(), tts), daemon=True)
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert spoken == ["नमस्ते"]
