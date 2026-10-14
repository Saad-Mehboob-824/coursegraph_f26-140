# Transcribe stage replies for tests

Hand-made in the shapes the stage caches: `captions_*.json` as `fetch_captions` returns
them (youtube-transcript-api snippets: text, start, duration) and `asr_small.json` as
`asr` returns faster-whisper segments. The auto track has the quirks of real auto
captions: overlapping times, `[Music]`, `>>` speaker marks, double-escaped
apostrophes, no punctuation, and one misheard "dykstra".
