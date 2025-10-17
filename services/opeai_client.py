from configparser import ConfigParser
from openai import OpenAI
import os
from threading import Lock

config = ConfigParser()
config.read('config/config.ini')  # fixed filename

class OpenAIClient:
    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_client()
        return cls._instance

    def _init_client(self):
        # try config.ini first, then environment variable
        api_key = config['OpenAI']['apiKey']
       
        
        if not api_key:
            raise RuntimeError("OpenAI API key not found in config.ini [openai]/api_key or OPENAI_API_KEY env var")

        self.client = OpenAI(api_key=api_key)

    def get_client(self) -> OpenAI:
        return self.client
