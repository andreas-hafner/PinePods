# PinePods AI (optional)

A small, **optional**, stateless sidecar that gives PinePods AI-powered features.
It is modeled on Immich's `immich-machine-learning` container: a separate service
the main PinePods API talks to over HTTP. If it isn't running, PinePods simply
hides/disables the AI features — nothing else breaks.

It provides **speech-to-text transcription** (GitHub #726) using
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) and **ad detection** (#790)
with a local GGUF model or a remote LLM endpoint. It holds no database
access and stores nothing persistent (aside from cached model weights).

## How it fits in

```
pinepods (rust-api)  --HTTP-->  pinepods-ai  (this service)
        |                              |
        +--- both mount the same downloads dir (this one read-only) ---+
```

The API sends a **file path** (under the shared downloads mount) and receives the
transcript text plus segment-level timestamps. Point the API at this service with
the `PINEPODS_AI_URL` env var (e.g. `http://pinepods-ai:8100`).

## Dynamic ads

Many podcasts insert different ads each time an episode is fetched, so ad times only
fit the copy they were detected on. The API prefers a server download when it
transcribes, records which copy it used (a fingerprint that ignores ID3 tags, plus
its length), links later server downloads of the episode to that copy, and redoes
the transcript when a download turns out to be a different copy. Players skip ads
only on the matching server download or a stream of the same length. For accurate
skipping, turn on server auto-download for podcasts with auto ad detection; the
"delete downloads when finished" setting keeps that from filling the disk.

## Endpoints

- `GET /health` — readiness + loaded model info.
- `POST /transcribe` — body `{ "file_path": "/opt/pinepods/downloads/.../ep.mp3", "language": null }`;
  returns `{ language, text, segments: [{start, end, text}], model, duration }`.

## Configuration (env)

Models are chosen in PinePods under Settings → AI and sent with each request. The
variables below describe the hardware and limits.

| Var | Default | Notes |
|-----|---------|-------|
| `WHISPER_DEVICE` | `cpu` | `cuda` with the `-cuda` image on an NVIDIA GPU |
| `WHISPER_COMPUTE_TYPE` | `int8` | e.g. `int8`, `float16` (GPU) |
| `WHISPER_BEAM_SIZE` | `5` | |
| `PINEPODS_AI_IDLE_UNLOAD` | `300` | free a model's RAM/VRAM after this many idle seconds; `0` keeps models loaded |
| `PINEPODS_AI_MAX_TRANSCRIBE_JOBS` | `1` | transcriptions run at once; the rest queue. Local LLM ad detection always runs one at a time |
| `AI_LLM_N_CTX` | `8192` | local LLM context window |
| `AI_LLM_MAX_TOKENS` | `1024` | |
| `PINEPODS_AI_PORT` | `8100` | |
| `PINEPODS_AI_MEDIA_BASE` | `/opt/pinepods/downloads` | transcription is confined to this dir |
| `PINEPODS_AI_TOKEN` | *(unset)* | if set, callers must send it as `X-AI-Token` |

`WHISPER_MODEL` and `AI_LLM_MODEL` only apply to direct API calls that name no model;
PinePods always names one.

## Images

- `latest` / `<version>`: CPU, amd64 + arm64. Local LLM ad detection needs AVX2 on x86-64
  (most Intel/AMD CPUs since 2013–2015, but not Atom or Celeron/Pentium J and N models);
  arm64 targets plain ARMv8. Transcription and remote LLM backends work on any CPU.
- `latest-cuda` / `<version>-cuda`: amd64, adds the CUDA 12 cuBLAS and cuDNN 9 libraries
  faster-whisper needs for `WHISPER_DEVICE=cuda`. Local LLM ad detection still runs on the CPU.
  Build it yourself with `docker build --build-arg GPU=cuda`.

## Run

```bash
docker build -t pinepods-ai ./pinepods-ai
docker run --rm -p 8100:8100 \
  -v /home/user/pinepods/downloads:/opt/pinepods/downloads:ro \
  -v pinepods-ai-models:/models \
  pinepods-ai
```

Or enable the commented-out `pinepods-ai` service in your
`deployment/docker/compose-files/docker-compose-*/docker-compose.yml` and set
`PINEPODS_AI_URL: http://pinepods-ai:8100` on the `pinepods` service.

### Optional speaker labels

On Linux amd64, set both `PINEPODS_AI_SPEAKER_SEGMENTATION` and
`PINEPODS_AI_SPEAKER_EMBEDDING` to local ONNX files mounted into the
sidecar container. Use the sherpa-onnx Pyannote 3.0 segmentation model and
a compatible 16 kHz speaker embedding model such as 3D-Speaker ERes2Net.
The amd64 image includes sherpa-onnx. For development outside Docker,
install the `speakers` extra.

With both paths configured, the regular transcription job (including
**Regenerate with AI**) uses Whisper word timestamps to split captions
by speaker. German sentence-start rules repair a narrow class of split
sentence boundaries and use voice embeddings to recheck short question/answer
turns. Ambiguous audio may have no label. Labels are
anonymous and local to the episode. A separate segmentation of the opening
helps recover short early turns, then maps them to the voices from the full
episode. This pass changes cue boundaries and
does not re-decode the text. With the variables unset, the sidecar
transcribes as before.

The speaker job also scans the entire episode for overlapping raw tracks
and short gaps or isolated changes in the assigned voice. It rechecks up
to 128 candidate windows with local audio context. A second window with
different context must corroborate overlapping speech before the job
withholds the affected words' speaker labels. Those words retain their
text and time range in the saved transcript. For fragmented sentences,
the job compares the complete sentence audio with sustained voice
references. Strong evidence can restore a dominant speaker across its
cues, including when a brief overlapping voice interrupted the alignment.
A sentence of at least 2.4 seconds that carries one label throughout is
screened once against the voice profiles. Its label changes only when the
profiles, nearby sustained speech of both voices and each half of the
sentence agree on the other voice. Short conflicting fragments follow the
majority label only with the same nearby evidence. Otherwise the existing
labels remain.

Unlabelled fragments without a sentence end take the voice of the
labelled words they run on into, and a fragment that completes an
unfinished labelled sentence takes that voice. Fragments between two
different voices stay unlabelled.

Complete unlabelled sentences can additionally be read from the
conversation by a local GGUF model. Set `PINEPODS_AI_SPEAKER_LLM` to a file
name in `PINEPODS_AI_MODELS_DIR`. The model sees the excerpt with its
anonymous labels and only decides, under a JSON schema, which earlier line
each sentence continues or responds to. The job derives the labels from
these relations and keeps a sentence unlabelled when the answer is
unclear, invalid or contradicted by the sentence's own audio. At most 64
passages are reviewed per episode. Transcript text stays on the host.
Small models judged turns unreliably in testing. Mistral Small 3.2 24B
(Q4_K_M, about 14 GB RAM) resolved the tested cases and added about
two and a half minutes on a 16-core CPU for a 68-minute episode.

### Optional Whisper glossary

Set `PINEPODS_AI_GLOSSARY` to a JSON object mapping a podcast's embedded
audio album or title to a list of spelling hints. For example:

```json
{"A Podcast": ["Example Name", "Example Product"]}
```

Matching is case insensitive and uses the entire album or title.
Episodes without a matching tag receive no hints. The hints go into
Whisper's decoding through the normal transcription flow, including
**Regenerate with AI**. They do not affect anonymous speaker labels.

With speaker processing active, close spelling variants are checked against
a short audio window before a configured spelling replaces them.
