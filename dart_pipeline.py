"""Root-level compatibility entry point for the local Tier 2 DART pipeline."""

import json
import sys

from tier2_nlp.dart_pipeline import DARTNote, format_to_dart_schema

__all__ = ["DARTNote", "format_to_dart_schema"]


if __name__ == "__main__":
    print(json.dumps(format_to_dart_schema(sys.stdin.read()), indent=2))
