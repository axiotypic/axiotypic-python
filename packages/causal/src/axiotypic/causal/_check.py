"""What a check found, and why."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Code(StrEnum):
    """The kind of a finding. The names match `AdjustmentCode` and `ModelCode` in Axiotypic's .NET libraries."""

    LATENT_ENDPOINT = "latent_endpoint"
    """The treatment or the outcome is latent."""
    LATENT_INPUT = "latent_input"
    """The model would adjust for a latent variable."""
    OPEN_BACK_DOOR = "open_back_door"
    """A shared cause still links treatment and outcome."""
    OPENED_COLLIDER = "opened_collider"
    """Adjusting for a shared effect, or for something it affects, created a link."""
    BLOCKED_CAUSAL_PATH = "blocked_causal_path"
    """The model adjusts for a variable that carries part of the effect."""
    OUTCOME_DESCENDANT = "outcome_descendant"
    """The model adjusts for something that the outcome affects."""
    MEDIATOR_DESCENDANT = "mediator_descendant"
    """The model adjusts for something that a mediator affects."""
    TREATMENT_ABSENT = "treatment_absent"
    """The model does not contain the treatment."""
    OUTCOME_INPUT = "outcome_input"
    """The model uses the outcome to predict itself."""
    UNKNOWN_INPUT = "unknown_input"
    """The model has an input that is not in the graph."""
    SET_MISMATCH = "set_mismatch"
    """The model adjusts for other variables than were declared."""
    NO_CAUSAL_PATH = "no_causal_path"
    """The graph implies no effect. Advisory."""
    TREATMENT_DESCENDANT = "treatment_descendant"
    """The model adjusts for something that the treatment affects, without harm in this graph. Advisory."""
    COARSE_INPUT = "coarse_input"
    """The model adjusts for a needed variable only in coarse form, such as age in bands. Advisory."""


_ADVISORY = frozenset({Code.NO_CAUSAL_PATH, Code.TREATMENT_DESCENDANT, Code.COARSE_INPUT})


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason why a check failed, or one thing to know about a check that passed."""

    code: Code
    variables: tuple[str, ...]
    """The variables concerned. For an open back door, those that could block the path."""
    message: str
    path: str | None = None
    """The path in the graph that explains the finding, such as `practice <- prior -> passed`."""

    @property
    def is_advisory(self) -> bool:
        """Whether the check can pass in spite of this finding."""
        return self.code in _ADVISORY

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" + (f" Path: {self.path}" if self.path else "")


class CausalCheckError(ValueError):
    """A required check failed. The message gives every finding."""


@dataclass(frozen=True, slots=True)
class Check:
    """The answer to one question about one set of adjustment variables.

    A pass means that the set is right if the graph is right. It says nothing about whether the graph is right, or
    whether the data can support the comparison.
    """

    treatment: str
    outcome: str
    adjustment: tuple[str, ...]
    findings: tuple[Finding, ...]
    set_aside: tuple[str, ...] = ()
    """Latent variables that the graph left out by assumption."""
    other_inputs: tuple[str, ...] = ()
    """Model inputs that the caller said are not in the graph, such as the index of a child."""

    @property
    def passed(self) -> bool:
        """Whether every finding is advisory."""
        return all(f.is_advisory for f in self.findings)

    @property
    def codes(self) -> frozenset[Code]:
        """The kinds of finding."""
        return frozenset(f.code for f in self.findings)

    def require(self) -> Check:
        """Return this check if it passed. Otherwise raise `CausalCheckError`, so that no model is fitted."""
        if not self.passed:
            raise CausalCheckError(str(self))
        return self

    def __str__(self) -> str:
        given = ", ".join(self.adjustment) or "nothing"
        lines = [f"{'Pass' if self.passed else 'Fail'}: effect of {self.treatment} on {self.outcome}, given {given}"]
        lines += [f"- {f}" for f in self.findings]
        if self.set_aside:
            lines.append(f"- Assumes no confounding by {', '.join(self.set_aside)}")
        if self.other_inputs:
            lines.append(f"- Not in the graph, and not checked: {', '.join(self.other_inputs)}")
        return "\n".join(lines)
