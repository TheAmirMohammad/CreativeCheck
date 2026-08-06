"""Policy = configuration, not code (ADR-0006). Merge order: defaults < placement < advertiser."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Action = Literal["off", "review", "reject"]


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unsafe_review: float = Field(0.5, ge=0, le=1)
    unsafe_reject: float = Field(0.9, ge=0, le=1)
    min_width: int = 0
    min_height: int = 0
    aspect_ratio: float | None = None  # width / height expected for the placement
    aspect_tolerance: float = 0.05
    aspect_action: Action = "review"
    resolution_action: Action = "reject"
    blur_min: float = 0.0  # Laplacian variance floor; 0 disables
    blur_action: Action = "review"
    max_text_ratio: float = 1.0  # 1.0 disables
    text_action: Action = "review"
    banned_phrases: list[str] = []
    claims_action: Action = "reject"
    duplicate_max_distance: int = 6
    duplicate_action: Action = "review"


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = ""
    defaults: Rules = Field(default_factory=lambda: Rules.model_validate({}))
    placements: dict[str, dict] = {}  # placement name -> partial Rules overrides
    advertisers: dict[str, dict] = {}  # advertiser id -> partial Rules overrides

    @model_validator(mode="after")
    def _overrides_valid(self):
        # validate every override (and every placement x advertiser combination) up front so a
        # bad PUT is rejected with 422 and never reaches the verdict path
        base = self.defaults.model_dump()
        for pl in [None, *self.placements]:
            for adv in [None, *self.advertisers]:
                merged = {**base, **(self.placements.get(pl, {}) if pl else {}),
                          **(self.advertisers.get(adv, {}) if adv else {})}  # fmt: skip
                r = Rules(**merged)
                if r.unsafe_review > r.unsafe_reject:
                    raise ValueError("unsafe_review must be <= unsafe_reject")
        return self

    def resolve(self, placement: str | None, advertiser: str | None) -> Rules:
        merged = self.defaults.model_dump()
        if placement:
            merged.update(self.placements[placement])
        if advertiser and advertiser in self.advertisers:
            merged.update(self.advertisers[advertiser])
        return Rules(**merged)


class Reason(BaseModel):
    code: str
    action: Literal["review", "reject"]
    detail: str


def evaluate(r: Rules, s: dict, claims_hits: list[str], dup: tuple[str, int] | None) -> list[Reason]:
    """Pure function: measured scores + rules -> reasons. Decision = worst action among them."""
    out: list[Reason] = []

    def add(code: str, action: str, detail: str) -> None:
        if action != "off":
            out.append(Reason(code=code, action=action, detail=detail))  # type: ignore[arg-type]

    if s["unsafe_score"] >= r.unsafe_reject:
        add("unsafe_content", "reject", f"score {s['unsafe_score']:.3f} >= {r.unsafe_reject}")
    elif s["unsafe_score"] >= r.unsafe_review:
        add("unsafe_content_borderline", "review", f"score {s['unsafe_score']:.3f} >= {r.unsafe_review}")
    if s["width"] < r.min_width or s["height"] < r.min_height:
        add("low_resolution", r.resolution_action,
            f"{s['width']}x{s['height']} < {r.min_width}x{r.min_height}")  # fmt: skip
    if r.aspect_ratio and abs(s["width"] / s["height"] / r.aspect_ratio - 1) > r.aspect_tolerance:
        add("wrong_aspect_ratio", r.aspect_action,
            f"{s['width'] / s['height']:.3f} vs expected {r.aspect_ratio:.3f}")  # fmt: skip
    if r.blur_min and s["blur"] < r.blur_min:
        add("blurry", r.blur_action, f"laplacian variance {s['blur']:.1f} < {r.blur_min}")
    if r.max_text_ratio < 1.0 and s["text_ratio"] > r.max_text_ratio:
        add("too_much_text", r.text_action, f"text coverage {s['text_ratio']:.2f} > {r.max_text_ratio}")
    for hit in claims_hits:
        add("disallowed_claim", r.claims_action, f"phrase '{hit}' found in image text")
    if dup and dup[1] <= r.duplicate_max_distance:
        add("near_duplicate", r.duplicate_action, f"hamming {dup[1]} to verdict {dup[0]}")
    return out


def decision(reasons: list[Reason]) -> str:
    if any(x.action == "reject" for x in reasons):
        return "reject"
    return "review" if reasons else "approve"
