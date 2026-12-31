
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)


class RelevanceCandidate(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    candidate_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class RelevanceRequest(BaseModel):
    """Request for semantic product classification."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(min_length=1)

    candidates: list[RelevanceCandidate] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_candidate_ids(self):
        ids = [
            candidate.candidate_id
            for candidate in self.candidates
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Candidate IDs must be unique."
            )

        return self


class RelevanceVerdict(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    candidate_id: str = Field(min_length=1)

    reason: str = Field(
        min_length=1,
        description=(
            "Justification concise en français "
            "de la décision de pertinence."
        ),
    )

    is_relevant: StrictBool = Field(
        description=(
            "True if the candidate satisfies the "
            "requested product category and its "
            "explicit semantic attributes."
        )
    )


class RelevanceResult(BaseModel):
    """One semantic verdict per candidate."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[RelevanceVerdict] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_verdict_ids(self):
        ids = [
            verdict.candidate_id
            for verdict in self.verdicts
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Verdict IDs must be unique."
            )

        return self
