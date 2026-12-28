import queue
import re
import sys
import threading
import time
from difflib import SequenceMatcher

from asr_client import ASRClient
from translator import GroqTranslator
from tts import TTSManager


TRANSLATION_QUEUE = queue.Queue()
SHUTDOWN = threading.Event()
LOCK = threading.Lock()
DUPLICATE_WINDOW = 10.0
LATEST_TEXT = ""
LATEST_TS = 0.0
LATEST_COMPLETED = False
CURRENT_PARTIAL_TEXT = ""
LAST_TRANSLATED_TEXT = ""
LAST_TRANSLATION_TIME = 0.0
CURRENT_UTTERANCE_ID = 0
LAST_FINAL_UTTERANCE_ID = -1
LAST_SEEN_TEXT = ""
LAST_TTS_FINISHED_AT = 0.0
ASR_PAUSE_UNTIL = 0.0
tts_manager = None


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[!-/:-@\[-`{-~।]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_duplicate(text):
    """True when text repeats what was translated a few seconds ago.

    A sentence that merely starts with the previous one is new speech.
    """
    if not LAST_TRANSLATED_TEXT or time.time() - LAST_TRANSLATION_TIME >= DUPLICATE_WINDOW:
        return False
    current = normalize_text(text)
    previous = normalize_text(LAST_TRANSLATED_TEXT)
    return SequenceMatcher(None, current, previous).ratio() > 0.95


def translate_worker(translator, tts):
    global LAST_TTS_FINISHED_AT, ASR_PAUSE_UNTIL
    while not SHUTDOWN.is_set():
        text = TRANSLATION_QUEUE.get()
        try:
            if text is None:
                return
            hindi = translator.translate_to_hindi(text)
            if hindi.strip():
                print(f"[Output] {hindi}")
                tts.speak(hindi)
                with LOCK:
                    LAST_TTS_FINISHED_AT = time.time()
                    ASR_PAUSE_UNTIL = LAST_TTS_FINISHED_AT + 2.5
            else:
                print(f"[Skipped] No usable translation for: {text}")
        except Exception as error:
            # One failed request must not stop the worker for the rest of the session.
            print(f"[Error] {error}")
        finally:
            TRANSLATION_QUEUE.task_done()


def stabilizer_worker():
    global LAST_TRANSLATED_TEXT, LAST_FINAL_UTTERANCE_ID, LAST_TRANSLATION_TIME
    while not SHUTDOWN.is_set():
        time.sleep(0.1)
        with LOCK:
            text = CURRENT_PARTIAL_TEXT.strip()
            ts = LATEST_TS
            completed = LATEST_COMPLETED
            utterance_id = CURRENT_UTTERANCE_ID
            asr_pause_until = ASR_PAUSE_UNTIL

        if not text or tts_manager.is_playing:
            continue
        if asr_pause_until and time.time() < asr_pause_until:
            continue

        if completed:
            if utterance_id == LAST_FINAL_UTTERANCE_ID:
                continue
            LAST_FINAL_UTTERANCE_ID = utterance_id
            if is_duplicate(text):
                continue
        else:
            # Fallback only when completed=True never arrives.
            if time.time() - ts < 3.0:
                continue
            if len(text) <= 20 or text == LAST_TRANSLATED_TEXT or is_duplicate(text):
                continue

        with LOCK:
            LAST_TRANSLATED_TEXT = text
            LAST_TRANSLATION_TIME = time.time()
        TRANSLATION_QUEUE.put(text)


def on_transcript(text, segments):
    global LATEST_TEXT, LATEST_TS, LATEST_COMPLETED, CURRENT_PARTIAL_TEXT, LAST_SEEN_TEXT, CURRENT_UTTERANCE_ID
    if not segments:
        return

    completed = any(seg.get("completed", False) for seg in segments)
    if text == LAST_SEEN_TEXT:
        return

    with LOCK:
        LATEST_TEXT = text
        LATEST_TS = time.time()
        LATEST_COMPLETED = completed
        if ASR_PAUSE_UNTIL and time.time() < ASR_PAUSE_UNTIL:
            LAST_SEEN_TEXT = text
            return

    LAST_SEEN_TEXT = text
    print(f"[Input] {text}")
    with LOCK:
        CURRENT_PARTIAL_TEXT = text
        if completed:
            CURRENT_UTTERANCE_ID += 1
        # keep current partial available for fallback; final segments are handled by stabilizer_worker


def main():
    translator = GroqTranslator()
    if translator.client is None:
        sys.exit("GROQ_API_KEY is not set. See the Setup section of README.md.")
    global tts_manager
    tts_manager = TTSManager()

    threading.Thread(target=translate_worker, args=(translator, tts_manager), daemon=True).start()
    threading.Thread(target=stabilizer_worker, daemon=True).start()

    client = ASRClient()
    if not client.connect(on_transcript):
        sys.exit("Could not reach the ASR server. Start it first: python server.py")

    try:
        client.start_microphone()
        print("[Cue] Start speaking in English now.")
        client.stream_microphone()
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        SHUTDOWN.set()
        TRANSLATION_QUEUE.put_nowait(None)
        try:
            client.close()
        except Exception:
            pass
        try:
            tts_manager.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
