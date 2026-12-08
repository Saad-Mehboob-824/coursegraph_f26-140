"""The one LLM client every stage uses (CLAUDE.md: modules/compiler/llm.py).

Since v1.1 the client lives in modules/compiler/adapters/llm.py, next to the Whisper and
embedding adapters. This module is that same module under its v1 name: importing
modules.compiler.llm returns modules.compiler.adapters.llm itself, so code and tests that
patch llm.BACKENDS, llm._LOADED or llm.CACHE_DIR patch the real client.
"""
import sys

from modules.compiler.adapters import llm as _client

sys.modules[__name__] = _client
