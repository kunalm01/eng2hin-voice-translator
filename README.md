# eng2hin-voice-translator

## Overview

Real-time English to Hindi voice translator. Speak English into the microphone; the app transcribes it locally with Whisper, translates it with a model hosted on Groq, and speaks the Hindi back.

## Architecture

![Architecture diagram](architecture.svg)

## Setup

You need Python 3.11 or newer, a microphone, a [Groq API key](https://console.groq.com/keys) and an internet connection (translation and speech synthesis are online services).

PyAudio needs the PortAudio library: `brew install portaudio` on macOS, `sudo apt install portaudio19-dev` on Debian or Ubuntu.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your-groq-api-key"
```

The translation model defaults to `openai/gpt-oss-120b`. Set `GROQ_MODEL` to use another one.

## Running Instructions

Terminal 1 (the first run downloads the Whisper `small` model, a few hundred MB):

```bash
python server.py
```

Wait for `Server listening`, then in terminal 2 (activate the virtual environment and export the key there too):

```bash
python client.py
```

## Design Decisions

* WhisperLive-style streaming ASR is implemented locally to keep the project self-contained.
* Groq is used for low-latency English-to-Hindi translation.
* Edge-TTS is used for natural Hindi speech synthesis.
* Transcript stabilization avoids translating partial ASR hypotheses too early.
* TTS feedback suppression avoids self-transcription loops.

## Edge Cases Handled

* Duplicate transcripts
* Partial transcript stabilization
* Named entity preservation
* TTS feedback suppression

## Tests

```bash
pip install pytest
pytest
```

The tests replace Groq with a stub, so they need no API key, microphone or model.

## Limitations

* ASR accuracy depends on microphone quality.
* Strong accents may affect transcription.
* Translation quality depends on LLM output.
* Network latency affects translation response time.
