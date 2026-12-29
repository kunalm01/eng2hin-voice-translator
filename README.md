# eng2hin voice translator

**For an English speaker talking to a Hindi listener: say a sentence, pause, and your computer says it in Hindi.**

No screenshot: it is a voice app that runs in a terminal. The diagram shows the whole path.

## How it works

```mermaid
flowchart TB
    subgraph L["Listen, on your computer"]
        direction LR
        U([You speak<br/>English]) --> A["Wait for<br/>a pause"] --> B["Whisper writes<br/>the words"] --> C["Drop<br/>repeats"]
    end
    subgraph R["Reply, with text sent online"]
        direction LR
        D["AI model<br/>translates<br/><i>Groq</i>"] --> E{"A real<br/>translation?"}
        E -- "yes" --> F["Say it in Hindi<br/><i>Edge TTS</i>"]
        E -- "no, twice" --> X["Skip it"]
    end
    L --> R
```

Your recorded voice stays on your computer. The text goes to Groq, and the Hindi reply goes to Microsoft's speech service.

**The one design decision that matters:** the model's reply is not trusted. A chat model can answer your question instead of translating it, so a reply that is much longer than what you said, or talks about translating, is rejected. It is asked once more with stricter wording, then the sentence is skipped.

## Limits

- It is turn by turn, not simultaneous. It waits for you to stop before it starts.
- What you say right after it stops talking can be dropped. This stops it from hearing itself.
- Saying the exact same sentence twice in a row can be ignored the second time.
- Pauses are found by loudness alone, so a quiet microphone or a noisy room will upset it.
- The reply check is rough: a short wrong answer can pass, and a long correct translation can be skipped.
- Playback is built around macOS. On Windows the Hindi audio will not play.
- The speech server has no password. Start it with `--host 127.0.0.1` so other machines cannot reach it.

## Run it

You need Python, a microphone, an internet connection and a [Groq API key](https://console.groq.com/keys).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your-groq-api-key"
python server.py --host 127.0.0.1
```

Wait for `Server listening`, then in a second terminal:

```bash
source .venv/bin/activate
export GROQ_API_KEY="your-groq-api-key"
python client.py
```

<details>
<summary>PortAudio, models, settings and tests</summary>

**PortAudio.** PyAudio needs it: `brew install portaudio` on macOS, `sudo apt install portaudio19-dev` on Debian or Ubuntu.

**Models**

| Step | Model | Change it with |
|---|---|---|
| Speech to text | faster-whisper `small`, on the CPU (downloaded on first run) | `python server.py --model ...` |
| Translation | `openai/gpt-oss-120b` on Groq | `GROQ_MODEL` |
| Hindi voice | `hi-IN-MadhurNeural` (Edge TTS) | `tts.py` |

**Tests.** They replace Groq with a stub, so they need no API key, microphone or speech model.

```bash
pip install pytest
pytest
```

</details>
