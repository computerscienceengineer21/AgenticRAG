"""Runtime compatibility shims loaded automatically by Python's site module.

This repo depends on a Ragas build that imports
`langchain_community.chat_models.vertexai.ChatVertexAI` unconditionally.
Some langchain-community builds no longer ship that module, which makes a
plain `import ragas` fail before any evaluation code can run.

The shim below restores the missing import path with a minimal placeholder
class so Ragas can import successfully. The placeholder is only used for
`isinstance` checks inside Ragas and is not used as an actual model backend.
"""

from __future__ import annotations

import sys
import types


def _install_langchain_vertexai_chat_shim() -> None:
    if "langchain_community.chat_models.vertexai" in sys.modules:
        return

    module = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:
        """Compatibility placeholder for older Ragas imports."""

    module.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = module


_install_langchain_vertexai_chat_shim()
