import torch

from cosynth.pipelines.a2s import clean_utterance


class LlamaWriter:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        quantize_4bit: bool = False,
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_new_tokens: int = 60,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        options = {"dtype": torch.bfloat16}
        if quantize_4bit:
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            options["device_map"] = device
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **options).eval()
        if not quantize_4bit:
            self.model.to(device)
        self.generation = {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
        }

    @torch.inference_mode()
    def __call__(self, conversations: list[list[dict]], n: int) -> list[list[str]]:
        prompts = [
            self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.device
        )
        output = self.model.generate(
            **inputs, num_return_sequences=n, pad_token_id=self.tokenizer.pad_token_id, **self.generation
        )
        texts = self.tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return [[clean_utterance(t) for t in texts[i * n : (i + 1) * n]] for i in range(len(conversations))]
