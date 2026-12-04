from dataclasses import dataclass
import streamlit as st
import config
from core.agent import AgentTools, RetentionAgent
from core.llm_client import LLMClient


@dataclass
class Ctx:
    repo: object
    predictor: object
    thr: dict
    silence: int
    llm: LLMClient

    def tools(self, actor="agent"):
        return AgentTools(self.repo, self.predictor, self.thr, self.silence, self.llm, actor)

    def agent(self):
        return RetentionAgent(self.tools())


def settings():
    s = st.session_state.setdefault("settings", {"medium": config.DEFAULT_THRESHOLDS["medium"], "high": config.DEFAULT_THRESHOLDS["high"],
                                                  "silence": config.SILENCE_DAYS, "llm": {}})
    return s


def make_ctx(repo, predictor) -> Ctx:
    s = settings()
    return Ctx(repo, predictor, {"medium": s["medium"], "high": s["high"]}, s["silence"], LLMClient.from_settings(s["llm"]))
