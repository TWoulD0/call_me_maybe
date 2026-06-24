"""Pydantic models validating the function-calling data boundaries."""

from typing import Any, Optional

from pydantic import BaseModel, field_validator


class Param(BaseModel):
    """Type specification for a single function parameter."""

    type: str

    @field_validator("type")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        """Reject empty or whitespace-only type names."""

        if not value.strip():
            raise ValueError("⚠️ parameter type must not be empty")
        return value


class FunctionDef(BaseModel):
    """A callable function definition loaded from the input file."""

    name: str
    description: str
    parameters: dict[str, Param]
    returns: Optional[dict[str, str]] = None

    @field_validator("name", "description")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        """Reject empty or whitespace-only names and descriptions."""

        if not value.strip():
            raise ValueError("⚠️ value must not be empty")
        return value


class Prompt(BaseModel):
    """A single natural-language prompt to process."""

    prompt: str

    @field_validator("prompt")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        """Reject empty or whitespace-only prompts."""

        if not value.strip():
            raise ValueError("⚠️ prompt must not be empty")
        return value


class Output(BaseModel):
    """Ready to be written to the results file."""

    prompt: str
    name: str
    parameters: dict[str, Any]
