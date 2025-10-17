from agents.agents import Agents
from config.prompts import Prompts
from schemas.schemas import Keywords

class EmailKeywordExtractorAgent(Agents):
    def __init__(self):
        super().__init__()
        self.prompt = Prompts.mail_to_keywords_conversion_prompt

    def run_agent(self, email_text):
        response = self.client.chat.completions.parse(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": email_text}
            ],
            response_format=Keywords,
            temperature=0.3,
        )
        keywords = response.choices[0].message.parsed.text
        return keywords
