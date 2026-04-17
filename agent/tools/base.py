"""Base class for all shopping tools."""

from typing import Any, Dict


class Tool:
    """Abstract base class for shopping agent tools."""

    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] = {}

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool with the given arguments.

        Returns:
            Dict containing the tool execution results.
        """
        raise NotImplementedError("Subclasses must implement execute()")

    def to_schema(self) -> Dict[str, Any]:
        """Convert the tool to a function-calling schema.

        Returns:
            Dict in OpenAI function-calling format.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
