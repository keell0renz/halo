"""Compatibility registration mapping ``qwen4_moe`` / ``qwen4_moe_text`` (e.g. ``Qwen/Qwen4-35B-A3B``) onto
Halo's ``qwen4_exp`` architecture (identical hyper-connections, GatedDeltaNet + QSA, PLE n-gram table, and
fused MoE layout) when upstream ``transformers`` does not yet register ``qwen4_moe`` natively."""

from __future__ import annotations

import logging

from halo.env import env_flag

logger = logging.getLogger(__name__)

_REGISTERED = False


def register_qwen4_moe_compat() -> bool:
    """Register ``qwen4_moe`` / ``qwen4_moe_text`` onto ``qwen4_exp`` Auto* mappings if not already present."""
    global _REGISTERED
    if _REGISTERED or not env_flag("HALO_QWEN4_MOE_COMPAT", True):
        return _REGISTERED

    try:
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoModel,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
        )
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # noqa: PLC0415
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (  # noqa: PLC0415
            Qwen4ExpConfig,
            Qwen4ExpTextConfig,
        )
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: PLC0415
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
            Qwen4ExpModel,
            Qwen4ExpTextModel,
        )
    except Exception:
        return False

    if "qwen4_moe" in CONFIG_MAPPING:
        _REGISTERED = True
        return True

    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"
        sub_configs = {
            **dict(getattr(Qwen4ExpConfig, "sub_configs", {})),
            "text_config": Qwen4MoeTextConfig,
        }

    class Qwen4MoeTextModel(Qwen4ExpTextModel):
        config_class = Qwen4MoeTextConfig

    class Qwen4MoeModel(Qwen4ExpModel):
        config_class = Qwen4MoeConfig

    class Qwen4MoeForCausalLM(Qwen4ExpForCausalLM):
        config_class = Qwen4MoeTextConfig

    class Qwen4MoeCompositeForCausalLM(Qwen4ExpForCausalLM):
        config_class = Qwen4MoeConfig

    class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
        config_class = Qwen4MoeConfig

    AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)
    AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
    AutoModel.register(Qwen4MoeTextConfig, Qwen4MoeTextModel, exist_ok=True)
    AutoModel.register(Qwen4MoeConfig, Qwen4MoeModel, exist_ok=True)
    AutoModelForCausalLM.register(Qwen4MoeTextConfig, Qwen4MoeForCausalLM, exist_ok=True)
    AutoModelForCausalLM.register(Qwen4MoeConfig, Qwen4MoeCompositeForCausalLM, exist_ok=True)
    AutoModelForImageTextToText.register(Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, exist_ok=True)
    _REGISTERED = True
    logger.info("Registered qwen4_moe/qwen4_moe_text compatibility alias onto Halo qwen4_exp.")
    return True
