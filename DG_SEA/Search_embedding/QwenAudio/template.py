"""Prompt templates for Qwen2-Audio."""
class Qwen2Audio_template:
    """Prepare the model-specific embedding inputs."""
    system_prompt:     str = 'You are a helpful assistant.'
    user_prompt:       str = '<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n{input}<|im_end|>\n'
    assistant_prompt:  str = '<|im_start|>assistant\n'

    def format_supervised_sample(self, raw_sample):
        prompt        = raw_sample['prompt']
        answer        = raw_sample['response']
        answer_prefix = raw_sample.get('response_prefix', '')

        formatted_prompt = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f'{self.assistant_prompt}'
        )

        formatted_response = answer_prefix + answer

        return {
            'prompt':   formatted_prompt,
            'response': formatted_response,
        }
