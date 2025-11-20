from abc import ABC, abstractmethod
from llm.auxiliary import Auxiliary

from utils.logger import Logger

class BaseAssessor(ABC):

    def __init__(self, logger: Logger, auxiliary: Auxiliary, config={}):
        self.logger = logger
        self.auxiliary = auxiliary
        self.config = config
        self.llm = self.auxiliary.get_api_generate_model()

    @abstractmethod
    def judge(self, query, jailbreak_response):
        pass