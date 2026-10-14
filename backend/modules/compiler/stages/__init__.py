"""Importing this package registers every plug. Add new plug modules to the list below."""
from modules.compiler.stages.ingest import fixture as _ingest_fixture            # noqa: F401
from modules.compiler.stages.ingest import youtube as _ingest_youtube            # noqa: F401
from modules.compiler.stages.transcribe import fixture as _tr_fixture            # noqa: F401
from modules.compiler.stages.transcribe import whisper as _tr_whisper            # noqa: F401
from modules.compiler.stages.segment import per_chunk as _seg_chunk              # noqa: F401
from modules.compiler.stages.segment import embedding_drop as _seg_emb          # noqa: F401
from modules.compiler.stages.extract import vocabulary as _ex_vocab              # noqa: F401
from modules.compiler.stages.extract import llm as _ex_llm                       # noqa: F401
from modules.compiler.stages.label_roles import cue_words as _lr_cue             # noqa: F401
from modules.compiler.stages.label_roles import llm as _lr_llm                   # noqa: F401
from modules.compiler.stages.merge import exact_name as _mg_exact                # noqa: F401
from modules.compiler.stages.merge import embed_llm as _mg_emb                   # noqa: F401
from modules.compiler.stages.edges import evidence as _ed_evidence               # noqa: F401
from modules.compiler.stages.calibrate import basic as _cal_basic                # noqa: F401
