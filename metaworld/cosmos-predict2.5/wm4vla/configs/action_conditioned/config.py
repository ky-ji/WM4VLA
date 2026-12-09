from cosmos_predict2._src.predict2.action.configs.action_conditioned.config import Config
from cosmos_predict2._src.predict2.action.configs.action_conditioned.config import make_config as _make_base_config
from wm4vla.configs.dreamdojo_registry import register_dreamdojo_models
from wm4vla.configs.k6_tree_registry import register_k6_tree_main_conditioning
from wm4vla.configs.tokenizer_registry import register_wm4vla_tokenizers


def make_config() -> Config:
    config = _make_base_config()
    register_wm4vla_tokenizers()
    register_k6_tree_main_conditioning()
    register_dreamdojo_models()
    return config
