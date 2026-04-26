import os
import torch
import warnings
from typing import List, Dict, Optional

warnings.filterwarnings('ignore')


class ModelInference:
    def __init__(self, model_dir: str = None, device: str = None):
        self.model_dir = model_dir
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self._initialized = False
    
    def _load_transformers_model(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, 
            trust_remote_code=True
        )
        self.model = self.model.half().eval().to(self.device)
        self._initialized = True
    
    def _load_minimind_model(self, weight: str = 'full_sft', hidden_size: int = 768, 
                             num_hidden_layers: int = 8, use_moe: bool = False,
                             save_dir: str = 'out', lora_weight: str = None):
        try:
            from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
            from model.model_lora import apply_lora, load_lora
            from trainer.trainer_utils import get_model_params
            from transformers import AutoTokenizer
            
            tokenizer_path = self.model_dir if self.model_dir else 'model'
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            
            config = MiniMindConfig(
                hidden_size=hidden_size,
                num_hidden_layers=num_hidden_layers,
                use_moe=use_moe,
                inference_rope_scaling=False
            )
            self.model = MiniMindForCausalLM(config)
            
            moe_suffix = '_moe' if use_moe else ''
            ckp = f'./{save_dir}/{weight}_{hidden_size}{moe_suffix}.pth'
            
            if os.path.exists(ckp):
                self.model.load_state_dict(torch.load(ckp, map_location=self.device), strict=True)
            else:
                raise FileNotFoundError(f"Model weight not found: {ckp}")
            
            if lora_weight and lora_weight != 'None':
                apply_lora(self.model)
                lora_path = f'./{save_dir}/{lora_weight}_{hidden_size}.pth'
                if os.path.exists(lora_path):
                    load_lora(self.model, lora_path)
            
            get_model_params(self.model, self.model.config)
            self.model = self.model.half().eval().to(self.device)
            self._initialized = True
            
        except ImportError as e:
            raise ImportError(f"MiniMind model modules not found: {e}")
    
    def load_model(self, mode: str = 'transformers', **kwargs):
        if mode == 'transformers':
            self._load_transformers_model()
        elif mode == 'minimind':
            self._load_minimind_model(**kwargs)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def generate_response(
        self, 
        user_input: str,
        history: List[Dict[str, str]] = None,
        max_new_tokens: int = 8192,
        temperature: float = 0.85,
        top_p: float = 0.95,
        open_thinking: bool = False,
        **kwargs
    ) -> str:
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call load_model() first.")
        
        conversation = []
        
        if history:
            conversation.extend(history)
        
        conversation.append({"role": "user", "content": user_input})
        
        inputs = self.tokenizer.apply_chat_template(
            conversation, 
            tokenize=False, 
            add_generation_prompt=True,
            open_thinking=open_thinking
        )
        
        inputs = self.tokenizer(inputs, return_tensors="pt", truncation=True).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                inputs=inputs["input_ids"], 
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens, 
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id, 
                eos_token_id=self.tokenizer.eos_token_id,
                top_p=top_p, 
                temperature=temperature, 
                repetition_penalty=1
            )
        
        response = self.tokenizer.decode(
            generated_ids[0][len(inputs["input_ids"][0]):], 
            skip_special_tokens=True
        )
        
        return response


_model_instance: Optional[ModelInference] = None


def get_model_instance(model_dir: str = None, **kwargs) -> ModelInference:
    global _model_instance
    
    if _model_instance is None:
        _model_instance = ModelInference(model_dir=model_dir)
        
        try:
            _model_instance.load_model(mode='transformers')
        except Exception as e1:
            try:
                _model_instance.load_model(mode='minimind', **kwargs)
            except Exception as e2:
                raise RuntimeError(f"Failed to load model: {e1}; {e2}")
    
    return _model_instance


def get_model_response(
    user_input: str,
    history: List[Dict[str, str]] = None,
    model_dir: str = None,
    **kwargs
) -> str:
    model = get_model_instance(model_dir=model_dir, **kwargs)
    return model.generate_response(user_input=user_input, history=history, **kwargs)
