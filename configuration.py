"""Declarative configuration and builders for trajectory segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable


class SegmentationMethod(str, Enum):
    """Segmentation algorithms exposed through :class:`SegmentationBuilder`."""

    HMM = "hmm"
    MOVEMENT_HMM = "movement_hmm"
    BCPA = "bcpa"
    BCPAHMM = "bcpahmm"
    PELT_CLUSTERING = "pelt_clustering"
    PELT_HMM = "pelt_hmm"
    CRITERIA = "criteria"


@dataclass(frozen=True)
class SegmentationConfig:
    """Reusable, serialisable description of one segmentation method."""

    method: SegmentationMethod
    parameters: dict[str, Any]

    def create(self):
        """Create a fresh annotator from this configuration."""
        options = dict(self.parameters)
        if self.method is SegmentationMethod.MOVEMENT_HMM:
            from .movement_hmm import MovementHMM

            return MovementHMM(**options)
        if self.method is SegmentationMethod.HMM:
            from .state_annotation import HMM

            return HMM(**options)
        if self.method in {SegmentationMethod.BCPA, SegmentationMethod.PELT_CLUSTERING}:
            from .BCPA import BCPA

            return BCPA(**options)
        if self.method in {SegmentationMethod.BCPAHMM, SegmentationMethod.PELT_HMM}:
            from .hybrid_annotation import BCPAHMM

            return BCPAHMM(**options)
        if self.method is SegmentationMethod.CRITERIA:
            from .criteria import CriterionAnnotator

            return CriterionAnnotator(**options)
        raise ValueError(f"Unsupported segmentation method: {self.method!r}")

    @property
    def num_states(self) -> int | None:
        """Configured state count, or ``None`` for rule-based segmentation."""
        value = self.parameters.get("num_states", self.parameters.get("num_clusters"))
        return None if value is None else int(value)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly configuration metadata."""
        parameters = {}
        for key, value in self.parameters.items():
            if key == "rules":
                parameters[key] = [getattr(rule, "label", repr(rule)) for rule in value]
            elif key == "features":
                parameters[key] = [getattr(feature, "value", str(feature)) for feature in value]
            elif key == "random_seeds":
                parameters[key] = list(value)
            else:
                parameters[key] = value
        return {"method": self.method.value, "parameters": parameters}


class SegmentationBuilder:
    """Fluent builder for HMM, BCPA, BCPAHMM, and criteria segmentation.

    Examples::

        hmm = SegmentationBuilder().hmm(states=3, features=("speed",)).build()
        hybrid = SegmentationBuilder().bcpahmm(states=4, penalty=8).build()
        rules = SegmentationBuilder().criteria(resting, moving).build()
    """

    def __init__(self, method: SegmentationMethod | str = SegmentationMethod.HMM):
        self._method = self._coerce_method(method)
        self._parameters: dict[str, Any] = self._default_parameters(self._method)

    def hmm(self, *, states: int = 3, features=None, **options: Any) -> "SegmentationBuilder":
        return self._select(
            SegmentationMethod.HMM,
            num_states=states,
            features=features,
            **options,
        )

    def bcpa(self, *, states: int = 3, features=None, penalty: float = 5.0,
             **options: Any) -> "SegmentationBuilder":
        return self._select(
            SegmentationMethod.BCPA,
            num_clusters=states,
            features=features,
            penalty=penalty,
            **options,
        )

    def movement_hmm(self, *, states: int = 3, **options: Any) -> "SegmentationBuilder":
        """Gamma step lengths and signed von Mises turning angles."""
        return self._select(SegmentationMethod.MOVEMENT_HMM, num_states=states, **options)

    def bcpahmm(self, *, states: int = 3, features=None, penalty: float = 5.0,
                **options: Any) -> "SegmentationBuilder":
        return self._select(
            SegmentationMethod.BCPAHMM,
            num_states=states,
            features=features,
            penalty=penalty,
            **options,
        )

    def pelt_clustering(self, *, states: int = 3, features=None, penalty: float = 5.0,
                        **options: Any) -> "SegmentationBuilder":
        """PELT/RBF boundaries followed by clustering of segment descriptors."""
        return self._select(SegmentationMethod.PELT_CLUSTERING, num_clusters=states,
                            features=features, penalty=penalty, **options)

    def pelt_hmm(self, *, states: int = 3, features=None, penalty: float = 5.0,
                 **options: Any) -> "SegmentationBuilder":
        """PELT/RBF boundaries with HMM posterior or Viterbi aggregation."""
        return self._select(SegmentationMethod.PELT_HMM, num_states=states,
                            features=features, penalty=penalty, **options)

    def criteria(self, *rules, observation_variance: float = 25.0,
                 **options: Any) -> "SegmentationBuilder":
        if len(rules) == 1 and not hasattr(rules[0], "label"):
            rules = tuple(rules[0])
        return self._select(
            SegmentationMethod.CRITERIA,
            rules=tuple(rules),
            observation_variance=observation_variance,
            **options,
        )

    def method(self, method: SegmentationMethod | str) -> "SegmentationBuilder":
        """Select a method before setting fields with :meth:`options`."""
        self._method = self._coerce_method(method)
        self._parameters = self._default_parameters(self._method)
        return self

    def states(self, count: int) -> "SegmentationBuilder":
        """Set the HMM state or BCPA cluster count for the selected method."""
        key = "num_clusters" if self._method in {SegmentationMethod.BCPA, SegmentationMethod.PELT_CLUSTERING} else "num_states"
        if self._method is SegmentationMethod.CRITERIA:
            raise ValueError("Criteria segmentation derives states from its labelled rules.")
        self._parameters[key] = count
        return self

    def features(self, *features) -> "SegmentationBuilder":
        if len(features) == 1 and not isinstance(features[0], str):
            try:
                features = tuple(features[0])
            except TypeError:
                pass
        self._parameters["features"] = tuple(features)
        return self

    def options(self, **options: Any) -> "SegmentationBuilder":
        self._parameters.update(options)
        return self

    def build(self) -> SegmentationConfig:
        config = SegmentationConfig(self._method, dict(self._parameters))
        # Constructor validation provides precise errors for unsupported or
        # contradictory options without fitting anything.
        config.create()
        return config

    def _select(self, method: SegmentationMethod, **parameters: Any) -> "SegmentationBuilder":
        self._method = method
        self._parameters = {
            key: value for key, value in parameters.items() if value is not None
        }
        return self

    @staticmethod
    def _coerce_method(method: SegmentationMethod | str) -> SegmentationMethod:
        try:
            return method if isinstance(method, SegmentationMethod) else SegmentationMethod(str(method).lower())
        except ValueError as exc:
            choices = ", ".join(item.value for item in SegmentationMethod)
            raise ValueError(f"Unknown segmentation method {method!r}; choose from: {choices}") from exc

    @staticmethod
    def _default_parameters(method: SegmentationMethod) -> dict[str, Any]:
        if method in {SegmentationMethod.BCPA, SegmentationMethod.PELT_CLUSTERING}:
            return {"num_clusters": 3}
        if method in {SegmentationMethod.HMM, SegmentationMethod.MOVEMENT_HMM,
                      SegmentationMethod.BCPAHMM, SegmentationMethod.PELT_HMM}:
            return {"num_states": 3}
        return {}


__all__ = ["SegmentationBuilder", "SegmentationConfig", "SegmentationMethod"]
