"""Prompt templates for LLaVA."""
from typing import Any

class Llava_template:
    system_prompt: str = ""
    user_prompt: str = 'USER: <image>\n{input}'
    assistant_prompt: str = '\nASSISTANT:{output_prefix}{output}'
    split_token: str = 'ASSISTANT:'

    def format_supervised_sample(self, raw_sample) :
        prompt = raw_sample['prompt']
        answer = raw_sample['response']
        answer_prefix = raw_sample['response_prefix']

        formatted_prompt = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f'{self.assistant_prompt.format(output_prefix=answer_prefix,output="")}'
        )
        formatted_answer = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f'{self.assistant_prompt.format(output_prefix=answer_prefix,output=answer)}'
        )

        return {
            'text': formatted_answer,
            'prompt': formatted_prompt,
            'response': answer
        }
