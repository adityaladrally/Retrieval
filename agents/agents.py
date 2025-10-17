
from abc import ABC, abstractmethod

from services.opeai_client import OpenAIClient




class Agents(ABC):
    def __init__(self):
        self.client = OpenAIClient().get_client()

    @abstractmethod
    def run_agent(self, *args, **kwargs):
        pass
