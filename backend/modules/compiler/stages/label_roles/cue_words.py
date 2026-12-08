"""Role plug for development: labels teach, use, review or forward from cue words in the
quote alone (v1's dev plug, kept so the tiny_ds pipeline is unchanged)."""
from contracts import Role
from modules.compiler.stage import PipelineContext, register

TEACH_CUES = ("is a ", "is an ", "is called", "we define", "definition", "means")
FORWARD_CUES = ("later", "next week", "next time")
REVIEW_CUES = ("last time", "recall", "remember")


@register
class CueWordRoles:
    name = "label_roles.cue_words"
    needs = ("mentions",)
    produces = "mentions"

    def run(self, ctx: PipelineContext, mentions):
        out = []
        for m in mentions:
            q = m.quote.lower()
            if any(k in q for k in REVIEW_CUES):
                role = Role.review
            elif any(k in q for k in FORWARD_CUES):
                role = Role.forward
            elif any(f"{m.concept_name.lower()}{s}" in q for s in [" " + c for c in TEACH_CUES]) or \
                 any(f"{m.concept_name.lower()}s{s}" in q for s in [" " + c for c in TEACH_CUES]):
                role = Role.teach
            else:
                role = Role.use
            out.append(m.model_copy(update={"role": role, "role_source": "cue_words"}))
        counts = {r.value: sum(1 for m in out if m.role == r) for r in Role}
        ctx.info(f"roles {counts}")
        return out
