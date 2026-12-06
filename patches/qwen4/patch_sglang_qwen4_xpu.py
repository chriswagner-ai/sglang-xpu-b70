#!/usr/bin/env python3
"""
patch_sglang_qwen4_xpu.py — Fail-closed SGLang-XPU Qwen4 + DFlash2 + Xe2 SYCL patcher.

Purpose:
  Applies upstream Qwen4 serving support (sgl-project/sglang#55220), Qwen4 DFlash
  aux hidden-state capture (sgl-project/sglang#45142), and Intel Arc Pro B70 (Xe2)
  XPU unlocks on top of `sgl-project/sglang` @ `23abe0e4f1550728a376cdf2307aeab0a563384d`
  (Apache-2.0 community release).

Usage:
  python3 patches/qwen4/patch_sglang_qwen4_xpu.py [/path/to/sglang/python/sglang]
  (If omitted, auto-detects the installed `sglang` package or `/sgl-workspace/sglang/python/sglang`.)

  Key XPU unlocks:
    1. Upstream PR #55220: Qwen4MoeConfig / Qwen4Config alias -> qwen4_exp,
       kv_fp4_quant support, Qwen4 reasoning_effort & chat_template_kwargs,
       auto qwen3/qwen3_coder parsers, dense/MoE helpers in qwen3_5.py.
    2. Upstream PR #45142: set_dflash_layers_to_capture on Qwen4Exp using
       hc_contract stream-mean capture at completed target layers (no +1 shift).
    3. AutoRound VL prefix normalization: maps SGLang's `model.layers.*` and
       stripped `.self_attn` module prefixes back to HF `model.language_model.layers.*`
       so extra_config / block_name_to_quantize match Qwen4-VL AutoRound checkpoints.
    4. Native Xe20 SYCL XMX DPAS INT4 W4A16 MoE (`sgl_kernel.fused_experts` ->
       `moe_grouped_mm_nt_xe20_w4a16`) for symmetric GPTQ/AutoRound W4A16 MoE
       with one-time load-time `bitwise_xor_(0x88)` (behind `B70_QWEN4_SYCL_W4A16_MOE=1`).
    5. Qwen4 native Xe20 SYCL kernels (`qwen4_ngram_hash`, `qwen4_gate_value`,
       `qwen4_gate_reduce`, `qwen4_short_conv_state`, `qwen4_verify_conv`,
       `fused_sigmoid_mul`) + USM pinned host PLE offload enabled on XPU.
    6. Pure-Triton, graph-safe QSA prefill/decode/verify & GPU graph metadata
       replay on XPU (`sparse_gqa_fwd_interface_triton`, `sparse_gqa_packed_decode_triton`,
       vectorized zero-sync `qsa_fast_topk`, `triton_expand_qsa_block_indices`,
       `qsa/graph_metadata.py`).

Version History:
  1.0.0 (2026-12-04): Initial fail-closed patcher for SGLang Qwen4 + DFlash2 + Xe2 XPU.
  1.1.0 (2026-12-04): Fix Qwen4 Vision multimodal content_format='openai' for Python Qwen4Tokenizer.
  1.2.0 (2026-12-04): Add fused XPU Triton qsa_mqa_decode (36-40x speedup, -8.9 ms/step @ 131K) & qsa_mqa_prefill (zero OOM @ 64K/131K).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _resolve_sglang_root() -> pathlib.Path:
    if len(sys.argv) > 1:
        if sys.argv[1] in ("-h", "--help"):
            print("Usage: python3 patch_sglang_qwen4_xpu.py [/path/to/sglang/python/sglang]")
            sys.exit(0)
        p = pathlib.Path(sys.argv[1]).expanduser().resolve()
        if (p / "sglang" / "srt").is_dir():
            p = p / "sglang"
        elif (p / "python" / "sglang" / "srt").is_dir():
            p = p / "python" / "sglang"
        if not (p / "srt").is_dir():
            raise SystemExit(f"FATAL: Not a valid sglang package directory (missing srt/): {p}")
        return p
    default_ws = pathlib.Path("/sgl-workspace/sglang/python/sglang")
    if (default_ws / "srt").is_dir():
        return default_ws
    spec = importlib.util.find_spec("sglang")
    if spec and spec.submodule_search_locations:
        cand = pathlib.Path(list(spec.submodule_search_locations)[0])
        if (cand / "srt").is_dir():
            return cand
    raise SystemExit(
        "FATAL: Could not locate sglang package. Pass path explicitly:\n"
        "  python3 patches/qwen4/patch_sglang_qwen4_xpu.py /path/to/sglang/python/sglang"
    )


ROOT = _resolve_sglang_root()


def _replace_once(path: pathlib.Path, old: str, new: str, desc: str) -> None:
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"[FAIL] {desc}: expected 1 match in {path}, found {count}"
        )
    path.write_text(text.replace(old, new, 1))
    print(f"[OK] {desc} ({path.relative_to(ROOT)})")


def patch_fp4_rope_fake_quant() -> None:
    p = ROOT / "kernels/ops/attention/dsv4/fp4_rope_fake_quant.py"
    _replace_once(
        p,
        "def rope_tail_fake_quant_fp4(\n    x: torch.Tensor,\n    freqs: torch.Tensor,",
        "def rope_tail_fake_quant_fp4(\n    x: torch.Tensor,\n    freqs: Optional[torch.Tensor],",
        "PR55220: Optional freqs in rope_tail_fake_quant_fp4",
    )
    _replace_once(
        p,
        "    f_real = torch.view_as_real(freqs.contiguous()).contiguous()",
        """    if freqs is None:
        assert rope_dim == 0 and positions is None
        f_real = x2
    else:
        f_real = torch.view_as_real(freqs.contiguous()).contiguous()""",
        "PR55220: Handle freqs=None in rope_tail_fake_quant_fp4",
    )


def patch_qwen4_config() -> None:
    p = ROOT / "srt/configs/qwen4_exp.py"
    _replace_once(
        p,
        "from transformers import PretrainedConfig",
        "import copy\nfrom typing import Optional\n\nfrom transformers import PretrainedConfig",
        "PR55220: Imports in configs/qwen4_exp.py",
    )
    _replace_once(
        p,
        "        index_share_for_mtp_iteration=True,\n        rope_parameters=None,",
        "        index_share_for_mtp_iteration=True,\n        kv_fp4_quant=False,\n        rope_parameters=None,",
        "PR55220: kv_fp4_quant arg in Qwen4ExpTextConfig",
    )
    _replace_once(
        p,
        "        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration\n",
        "        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration\n        self.kv_fp4_quant = kv_fp4_quant\n",
        "PR55220: store kv_fp4_quant on Qwen4ExpTextConfig",
    )
    tail = """

class _Qwen4ConfigAlias(Qwen4ExpConfig):
    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        normalized = normalize_qwen4_config_dict(
            {**config_dict, "model_type": cls.model_type}
        )
        return Qwen4ExpConfig.from_dict(normalized, **kwargs)


class Qwen4MoeConfig(_Qwen4ConfigAlias):
    model_type = "qwen4_moe"


class Qwen4Config(_Qwen4ConfigAlias):
    model_type = "qwen4"


QWEN4_MODEL_TYPES = (Qwen4MoeConfig.model_type, Qwen4Config.model_type)
_QWEN4_ARCHITECTURES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4ForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}


def normalize_qwen4_config_dict(config_dict: dict) -> Optional[dict]:
    model_type = config_dict.get("model_type")
    if model_type not in QWEN4_MODEL_TYPES:
        return None
    normalized = copy.deepcopy(config_dict)
    normalized["model_type"] = Qwen4ExpConfig.model_type
    normalized["architectures"] = [
        _QWEN4_ARCHITECTURES.get(arch, arch)
        for arch in normalized.get("architectures") or []
    ]
    text_config = normalized.get("text_config")
    if isinstance(text_config, dict):
        text_config["model_type"] = Qwen4ExpTextConfig.model_type
        text_config["source_model_type"] = model_type
    else:
        text_config = normalized
        text_config["source_model_type"] = model_type
    text_config.setdefault("kv_fp4_quant", True)
    if model_type == "qwen4" and not text_config.get("num_experts"):
        text_config["num_experts"] = None
    vision_config = normalized.get("vision_config")
    if isinstance(vision_config, dict):
        vision_config["model_type"] = Qwen4ExpVisionConfig.model_type
    return normalized
"""
    text = p.read_text()
    if "class Qwen4MoeConfig" in text:
        raise RuntimeError("Qwen4MoeConfig already exists")
    p.write_text(text + tail)
    print(f"[OK] PR55220: Add Qwen4MoeConfig/Qwen4Config aliases ({p.relative_to(ROOT)})")


def patch_hf_transformers() -> None:
    p_common = ROOT / "srt/hf_transformers/common.py"
    _replace_once(
        p_common,
        "from sglang.srt.configs.internvl import InternVLChatConfig",
        "from sglang.srt.configs.internvl import InternVLChatConfig\nfrom sglang.srt.configs.qwen4_exp import Qwen4Config, Qwen4MoeConfig",
        "PR55220: Import Qwen4Config/Qwen4MoeConfig in hf_transformers/common.py",
    )
    _replace_once(
        p_common,
        "# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema.",
        """for _qwen4_config_cls in (Qwen4MoeConfig, Qwen4Config):
    try:
        AutoConfig.register(_qwen4_config_cls.model_type, _qwen4_config_cls)
    except ValueError as e:
        err = str(e).lower()
        if "already registered" not in err and "already used" not in err:
            logger.warning(
                "Failed to register config %s: %s", _qwen4_config_cls.model_type, e
            )

# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema.""",
        "PR55220: Register qwen4_moe and qwen4 with AutoConfig",
    )

    p_cfg = ROOT / "srt/hf_transformers/config.py"
    _replace_once(
        p_cfg,
        "from sglang.srt.connector import create_remote_connector",
        """from sglang.srt.configs.qwen4_exp import (
    QWEN4_MODEL_TYPES,
    Qwen4ExpConfig,
    normalize_qwen4_config_dict,
)
from sglang.srt.connector import create_remote_connector""",
        "PR55220: Import normalize_qwen4_config_dict in hf_transformers/config.py",
    )
    _replace_once(
        p_cfg,
        "def _try_load_longcat_config(",
        """def _try_load_qwen4_config(model, config_dict, unused_kwargs):
    normalized = normalize_qwen4_config_dict(config_dict)
    if normalized is None:
        return None
    config = Qwen4ExpConfig.from_dict(normalized, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def _try_load_longcat_config(""",
        "PR55220: Define _try_load_qwen4_config",
    )
    _replace_once(
        p_cfg,
        """        config = _try_load_speculators_qwen3_dense_config(
            model, config_dict, unused_kwargs
        )""",
        """        config = _try_load_qwen4_config(model, config_dict, unused_kwargs)
        if config is None:
            config = _try_load_speculators_qwen3_dense_config(
                model, config_dict, unused_kwargs
            )""",
        "PR55220: Call _try_load_qwen4_config in HfModelConfigParser.parse",
    )
    _replace_once(
        p_cfg,
        "            if not isinstance(config, (Mamba2Config, MambaConfig, FalconMambaConfig)):",
        """            if config_dict.get("model_type") in QWEN4_MODEL_TYPES:
                config = _try_load_qwen4_config(model, config_dict, unused_kwargs)
            elif not isinstance(config, (Mamba2Config, MambaConfig, FalconMambaConfig)):""",
        "PR55220: Avoid overwriting normalized Qwen4 config in _CONFIG_REGISTRY reload",
    )


def patch_serving_chat_and_parsers() -> None:
    p_chat = ROOT / "srt/entrypoints/openai/serving_chat.py"
    _replace_once(
        p_chat,
        "class OpenAIServingChat(OpenAIServingBase):",
        """_QWEN4_TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")
_QWEN4_REASONING_EFFORTS = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}


def _qwen4_reasoning_effort(effort):
    if isinstance(effort, str) and effort.lower() in _QWEN4_REASONING_EFFORTS:
        return _QWEN4_REASONING_EFFORTS[effort.lower()]
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        if 0 <= effort <= 1:
            if effort == 0:
                return "off"
            return "low" if effort < 1 / 3 else "high" if effort < 2 / 3 else "xhigh"
    raise ValueError(
        f"Unsupported reasoning_effort {effort!r} for Qwen4; expected one of "
        f"{sorted(_QWEN4_REASONING_EFFORTS)} or a number in [0, 1]"
    )


def _normalize_qwen4_request(request: ChatCompletionRequest) -> None:
    kwargs = dict(request.chat_template_kwargs or {})
    dropped = sorted(set(kwargs) - set(_QWEN4_TEMPLATE_KWARGS) - {"thinking"})
    if dropped:
        logger.warning("Qwen4 tokenizer ignores chat_template_kwargs %s", dropped)
    kwargs = {k: v for k, v in kwargs.items() if k in _QWEN4_TEMPLATE_KWARGS}
    effort = kwargs.get("reasoning_effort", request.reasoning_effort)
    if effort is not None:
        kwargs["reasoning_effort"] = _qwen4_reasoning_effort(effort)
        if kwargs["reasoning_effort"] == "off":
            kwargs["enable_thinking"] = False
    request.chat_template_kwargs = kwargs
    request.reasoning_effort = None


class OpenAIServingChat(OpenAIServingBase):""",
        "PR55220: Add Qwen4 request normalization helpers",
    )
    _replace_once(
        p_chat,
        """        self.is_gigachat4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type == "gigachat4"
        )""",
        """        self.is_gigachat4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type == "gigachat4"
        )
        self.is_qwen4_tokenizer = any(
            cls.__name__.startswith("Qwen4Tokenizer")
            for cls in type(getattr(self.tokenizer_manager, "tokenizer", None)).__mro__
        )""",
        "PR55220: Detect Qwen4Tokenizer in OpenAIServingChat",
    )
    _replace_once(
        p_chat,
        """        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)

        normalize_hunyuan_reasoning_effort(""",
        """        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)
        if self.is_qwen4_tokenizer:
            _normalize_qwen4_request(request)
            if self.reasoning_parser:
                request.skip_special_tokens = False

        normalize_hunyuan_reasoning_effort(""",
        "PR55220: Apply _normalize_qwen4_request in _process_messages",
    )
    _replace_once(
        p_chat,
        """            # Split apply_chat_template(tokenize=True) into render + encode so we""",
        """            if self.is_qwen4_tokenizer:
                extra_template_kwargs = {
                    k: v
                    for k, v in extra_template_kwargs.items()
                    if k in _QWEN4_TEMPLATE_KWARGS
                }

            # Split apply_chat_template(tokenize=True) into render + encode so we""",
        "PR55220: Filter extra_template_kwargs for Qwen4Tokenizer",
    )

    _replace_once(
        p_chat,
        """        template_content_format = self.template_manager.jinja_template_content_format""",
        """        template_content_format = self.template_manager.jinja_template_content_format
        if self.is_qwen4_tokenizer and template_content_format == "string":
            # Qwen4Tokenizer renders structured OpenAI content parts natively in Python
            # (encoding_qwen4.py); falling back to "string" strips all image_url/video_url parts.
            template_content_format = "openai"
""",
        "Qwen4 Vision fix: Use 'openai' content format for Python Qwen4Tokenizer",
    )
    p_tmgr = ROOT / "srt/parser/template_manager.py"
    _replace_once(
        p_tmgr,
        """                else:
                    # Default to string content format if no template was found
                    self._jinja_template_content_format = "string"
                    logger.info(
                        "No chat template found, defaulting to 'string' content format"
                    )""",
        """                else:
                    tok_obj = getattr(tokenizer_manager, "tokenizer", None)
                    is_qwen4_tok = any(
                        cls.__name__.startswith("Qwen4Tokenizer")
                        for cls in type(tok_obj).__mro__
                    )
                    if is_qwen4_tok:
                        self._jinja_template_content_format = "openai"
                        logger.info(
                            "Detected Python Qwen4Tokenizer (no Jinja string); using 'openai' content format for multimodal support"
                        )
                    else:
                        # Default to string content format if no template was found
                        self._jinja_template_content_format = "string"
                        logger.info(
                            "No chat template found, defaulting to 'string' content format"
                        )""",
        "Qwen4 Vision fix: Set template_manager content format='openai' for Qwen4Tokenizer",
    )

    p_tpl = ROOT / "srt/parser/template_detection.py"
    _replace_once(
        p_tpl,
        "def _architecture_auto_parsers(",
        """_QWEN4_MODEL_TYPES = ("qwen4", "qwen4_moe")


def _is_qwen4_checkpoint(config) -> bool:
    text_config = getattr(config, "text_config", config)
    return any(
        value in _QWEN4_MODEL_TYPES
        for value in (
            getattr(config, "model_type", None),
            getattr(text_config, "model_type", None),
            getattr(text_config, "source_model_type", None),
        )
    )


def _architecture_auto_parsers(""",
        "PR55220: Add _is_qwen4_checkpoint helper",
    )
    _replace_once(
        p_tpl,
        """    elif arch == "MiniMaxM2ForCausalLM" or model_type == "minimax_m2":
        reasoning_parser, tool_call_parser = "minimax", "minimax-m2"
    else:""",
        """    elif arch == "MiniMaxM2ForCausalLM" or model_type == "minimax_m2":
        reasoning_parser, tool_call_parser = "minimax", "minimax-m2"
    elif _is_qwen4_checkpoint(config):
        reasoning_parser, tool_call_parser = "qwen3", "qwen3_coder"
    else:""",
        "PR55220: Auto-select qwen3 / qwen3_coder parsers for Qwen4 checkpoints",
    )


def patch_qwen3_5_and_overrides() -> None:
    p_35 = ROOT / "srt/models/qwen3_5.py"
    _replace_once(
        p_35,
        """def _qwen3_5_is_moe(config: Qwen3_5TextConfig) -> bool:
    \"\"\"Whether the model's layers run sparse MoE blocks rather than dense MLPs:
    every layer of either kind alike.\"\"\"
    return config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES""",
        """def _qwen3_5_is_moe(config: Qwen3_5TextConfig) -> bool:
    \"\"\"Whether the model's layers run sparse MoE blocks rather than dense MLPs:
    every layer of either kind alike.\"\"\"
    if config.model_type == "qwen4_exp_text":
        return config.num_experts is not None
    return config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES


def _qwen3_5_is_dense(config: Qwen3_5TextConfig) -> bool:
    if config.model_type == "qwen4_exp_text":
        return config.num_experts is None
    return config.model_type == "qwen3_5_text\"""",
        "PR55220: Add qwen4_exp_text support to _qwen3_5_is_moe/_is_dense",
    )
    text_35 = p_35.read_text()
    text_35 = text_35.replace(
        'elif config.model_type == "qwen3_5_text":',
        "elif _qwen3_5_is_dense(config):",
    )
    text_35 = text_35.replace(
        'if config.model_type == "qwen3_5_text":',
        "if _qwen3_5_is_dense(config):",
    )
    text_35 = text_35.replace(
        "is_moe = config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES",
        "is_moe = _qwen3_5_is_moe(config)",
    )
    text_35 = text_35.replace(
        "if text_config.model_type not in _QWEN3_5_MOE_TEXT_MODEL_TYPES:",
        "if not _qwen3_5_is_moe(text_config):",
    )
    p_35.write_text(text_35)
    print(f"[OK] PR55220: Update dense/MoE checks in ({p_35.relative_to(ROOT)})")

    p_ov = ROOT / "srt/arg_groups/model_overrides/qwen4_exp.py"
    _replace_once(
        p_ov,
        """        overrides["ple_offload_embedding"] = (
            get_platform().is_cuda
            and model_config_of(server_args).dtype == torch.bfloat16
        )""",
        """        overrides["ple_offload_embedding"] = (
            (get_platform().is_cuda or get_platform().is_xpu)
            and model_config_of(server_args).dtype == torch.bfloat16
        )""",
        "XPU: Enable PLE pinned host offload by default on XPU",
    )
    _replace_once(
        p_ov,
        """    text_config = getattr(hf_config, "text_config", hf_config)
    if (""",
        """    text_config = getattr(hf_config, "text_config", hf_config)
    if cfg.enable_layernorm_sp and getattr(text_config, "num_experts", None) is None:
        raise ValueError("--enable-layernorm-sp does not support dense Qwen4-Exp yet")
    if (""",
        "PR55220: Dense Qwen4 layernorm-sp guard",
    )


def patch_qwen4_exp_model() -> None:
    p = ROOT / "srt/models/qwen4_exp.py"
    _replace_once(
        p,
        "from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul",
        """from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.kernels.ops.layernorm.mhc import hc_contract
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv""",
        "PR45142+PR55220: Imports hc_contract and fake_quant_compressed_kv in qwen4_exp.py",
    )
    _replace_once(
        p,
        "from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, is_npu, logger",
        """from sglang.srt.utils import (
    get_bool_env_var,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_xpu,
    logger,
)""",
        "PR55220+XPU: Import is_gfx95_supported and is_xpu in qwen4_exp.py",
    )
    _replace_once(
        p,
        "_is_cuda = is_cuda()",
        "_is_cuda = is_cuda()\n_is_xpu = is_xpu()",
        "XPU: Define _is_xpu in qwen4_exp.py",
    )
    _replace_once(
        p,
        "        or not is_cuda()\n",
        "        or not (is_cuda() or is_xpu())\n",
        "XPU: Allow _use_qwen4_varlen_prefill on XPU",
    )
    _replace_once(
        p,
        "def _has_ple(layer_id, config) -> bool:",
        """def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:
        return False
    if _is_cuda:
        return torch.cuda.get_device_capability(x.device) >= (8, 9)
    return is_gfx95_supported()


def _kv_fp4_round_trip(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    if not _fused_kv_fp4_supported(x, head_dim):
        return fake_quant_compressed_kv(x)
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
        rope_tail_fake_quant_fp4,
    )

    return rope_tail_fake_quant_fp4(
        x.view(x.shape[0], x.shape[1] // head_dim, head_dim),
        None,
        0,
        compressed_kv=True,
    ).view(x.shape)


def _has_ple(layer_id, config) -> bool:""",
        "PR55220: Add _kv_fp4_round_trip helpers in qwen4_exp.py",
    )
    _replace_once(
        p,
        "        self.is_qsa = is_qwen_qsa(config)\n",
        "        self.is_qsa = is_qwen_qsa(config)\n        self.kv_fp4_quant = getattr(config, 'kv_fp4_quant', False)\n",
        "PR55220: Store kv_fp4_quant on Qwen4ExpAttentionDecoderLayer",
    )
    _replace_once(
        p,
        """        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )""",
        """        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        if self.kv_fp4_quant:
            k = _kv_fp4_round_trip(k, self.head_dim)
            v = _kv_fp4_round_trip(v, self.head_dim)""",
        "PR55220: Apply KV FP4 round-trip when kv_fp4_quant=True",
    )
    _replace_once(
        p,
        """        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:""",
        """        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            elif attn_output.is_xpu:
                import sgl_kernel
                gate_2d = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = sgl_kernel.fused_sigmoid_mul(
                    attn_output.contiguous(), gate_2d.contiguous(), inplace=True
                )
            else:""",
        "XPU: Dispatch attention output gate to native Xe20 SYCL sgl_kernel.fused_sigmoid_mul",
    )

    # PR #45142: DFlash aux hidden state capture on Qwen4ExpModel & Qwen4ExpForConditionalGeneration
    _replace_once(
        p,
        """        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(""",
        """        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.dflash_layer_ids: Tuple[int, ...] = ()
        self.has_ple = any(""",
        "PR45142: Add dflash_layer_ids attribute on Qwen4ExpModel",
    )
    _replace_once(
        p,
        "    def prewarm_fused_hc(self) -> None:",
        """    def set_dflash_completed_layers_to_capture(self, layer_ids: list[int]) -> None:
        outside = [i for i in layer_ids if not self.start_layer <= i < self.end_layer]
        if outside:
            raise ValueError(
                f"DFLASH target layers {outside} are outside the layers "
                f"[{self.start_layer}, {self.end_layer}) of the last pipeline stage, "
                "where Qwen4-Exp captures aux hidden states."
            )
        self.dflash_layer_ids = tuple(layer_ids)

    def prewarm_fused_hc(self) -> None:""",
        "PR45142: Add set_dflash_completed_layers_to_capture",
    )
    _replace_once(
        p,
        """                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

            prepared_norm = norms.output""",
        """                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                )

            prepared_norm = norms.output
            if i in self.dflash_layer_ids:
                # DFlash drafters are trained on layer i's completed streams,
                # averaged over hc_count streams via hc_contract.
                aux_hidden_states.capture(
                    hc_contract(hidden_states, self.hc_count), owned=True
                )""",
        "PR45142: Capture completed layer stream mean into aux_hidden_states",
    )
    _replace_once(
        p,
        """        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states""",
        """        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
        if self.dflash_layer_ids:
            if shards_rows:
                aux_hidden_states = AuxHiddenStateList(
                    cp_gather_after_forward(aux_hidden_state, forward_batch)
                    for aux_hidden_state in aux_hidden_states
                )
            return hidden_states, aux_hidden_states
        if shards_rows:
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states
        return hidden_states""",
        "PR45142: Return (hidden_states, aux_hidden_states) when DFlash capture is active",
    )
    _replace_once(
        p,
        """        if isinstance(model_output, PPProxyTensors):
            return model_output""",
        """        # Under aux capture, Qwen3VLForConditionalGeneration unpacks the tuple.
        if isinstance(model_output, PPProxyTensors) or self.dflash_layer_ids:
            return model_output""",
        "PR45142: Propagate aux tuple through Qwen4ExpVLModel",
    )
    _replace_once(
        p,
        """@triton.jit
def _gather_ple_embedding_from_pinned_kernel(""",
        """@triton.jit
def _gather_ple_embedding_from_pinned_chunked_kernel(
    chunk_ptrs_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    chunk_rows,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    chunk_idx = local_idx // chunk_rows
    row_in_chunk = local_idx - chunk_idx * chunk_rows
    base_addr = tl.load(chunk_ptrs_ptr + chunk_idx)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        weight_ptr = base_addr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = base_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + row_in_chunk * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(""",
        "XPU: Add chunked USM pinned host PLE gather kernel (bypasses 16 GiB Level Zero single-alloc cap)",
    )
    _replace_once(
        p,
        """        source_weight = embedding.weight
        host_table = allocate_ple_host_table(
            shape=source_weight.shape,
            dtype=source_weight.dtype,
            backend=backend,
            table_dir=table_dir,
            # Each TP rank holds a different vocabulary shard of the same shape.
            tag=(
                f"rows{self.shard_indices.org_vocab_start_index}"
                f"-{self.shard_indices.org_vocab_end_index}"
            ),
        )""",
        """        source_weight = embedding.weight
        self._xpu_pinned_chunks = None
        self._xpu_chunk_rows = 0
        self._xpu_chunk_ptrs_cache = {}
        _xpu_max_chunk_bytes = 8 * 1024 * 1024 * 1024
        _total_bytes = int(source_weight.numel()) * int(source_weight.element_size())
        if _is_xpu and backend == "pinned" and _total_bytes > _xpu_max_chunk_bytes:
            # Level Zero caps single zeMemAllocHost allocations at 16 GiB (and PyTorch's
            # CachingHostAllocator rounds up to power-of-two). Split into <=8 GiB pinned
            # chunks so BF16 (38.15 GiB) and FP8 (19.07 GiB) tables fit cleanly on TP=1..4.
            total_rows, dim = int(source_weight.shape[0]), int(source_weight.shape[1])
            row_bytes = dim * int(source_weight.element_size())
            # Keep each chunk <= 4 GiB so PyTorch's power-of-two rounding never wastes >2x.
            target_chunk_bytes = 4 * 1024 * 1024 * 1024
            chunk_rows = max(1, target_chunk_bytes // row_bytes)
            chunks = []
            offset = 0
            while offset < total_rows:
                n = min(chunk_rows, total_rows - offset)
                chunks.append(
                    torch.empty((n, dim), dtype=source_weight.dtype, device="cpu", pin_memory=True)
                )
                offset += n
            self._xpu_pinned_chunks = chunks
            self._xpu_chunk_rows = chunk_rows
            logger.info(
                "XPU chunked pinned PLE host table: %d rows x %d (%s) -> %d chunks of <=%d rows (%.2f GiB total)",
                total_rows, dim, source_weight.dtype, len(chunks), chunk_rows, _total_bytes / (1024**3),
            )
            host_table = torch.empty((1, dim), dtype=source_weight.dtype, device="cpu")
        else:
            host_table = allocate_ple_host_table(
                shape=source_weight.shape,
                dtype=source_weight.dtype,
                backend=backend,
                table_dir=table_dir,
                # Each TP rank holds a different vocabulary shard of the same shape.
                tag=(
                    f"rows{self.shard_indices.org_vocab_start_index}"
                    f"-{self.shard_indices.org_vocab_end_index}"
                ),
            )""",
        "XPU: Allocate chunked <=4 GiB USM pinned PLE slices on XPU",
    )
    _replace_once(
        p,
        """            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                table.data_ptr(),
                ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=vocab_start,
                tp_vocab_end=vocab_end,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                BLOCK_D=self._block_d,
            )""",
        """            if self._xpu_pinned_chunks is not None:
                dev = ids.device
                ptrs = self._xpu_chunk_ptrs_cache.get(dev)
                if ptrs is None:
                    ptrs = torch.tensor(
                        [c.data_ptr() for c in self._xpu_pinned_chunks],
                        dtype=torch.int64,
                        device=dev,
                    )
                    self._xpu_chunk_ptrs_cache[dev] = ptrs
                _gather_ple_embedding_from_pinned_chunked_kernel[(flat_ids.numel(),)](
                    ptrs,
                    ids,
                    output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=vocab_start,
                    tp_vocab_end=vocab_end,
                    chunk_rows=self._xpu_chunk_rows,
                    is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                    BLOCK_D=self._block_d,
                )
            else:
                _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                    table.data_ptr(),
                    ids,
                    output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=vocab_start,
                    tp_vocab_end=vocab_end,
                    is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                    BLOCK_D=self._block_d,
                )""",
        "XPU: Dispatch chunked pinned PLE gather kernel inside XPUGraph",
    )
    _replace_once(
        p,
        """                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )""",
        """                src_slice = loaded_weight[src_start : src_start + n_rows].to(
                    device=emb.weight.device, dtype=emb.weight.dtype
                )
                chunks = getattr(emb, "_xpu_pinned_chunks", None)
                if chunks is not None:
                    c_rows = emb._xpu_chunk_rows
                    rem = n_rows
                    pos = local_start
                    s_off = 0
                    while rem > 0:
                        ci = pos // c_rows
                        co = pos - ci * c_rows
                        take = min(rem, chunks[ci].shape[0] - co)
                        chunks[ci][co : co + take].copy_(src_slice[s_off : s_off + take])
                        pos += take
                        s_off += take
                        rem -= take
                else:
                    emb.weight.data[local_start : local_start + n_rows].copy_(src_slice)""",
        "XPU: Copy PLE shards cleanly into chunked pinned host slices",
    )
    _replace_once(
        p,
        """    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head""",
        """    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        # No +1 shift: capture runs after layer k completes.
        self.model.set_dflash_completed_layers_to_capture(layer_ids)""",
        "PR45142: Add set_dflash_layers_to_capture on Qwen4ExpForConditionalGeneration",
    )


def patch_qwen4_xpu_kernels() -> None:
    # 1. qwen4_ngram.py -> route XPU to native Xe20 SYCL sgl_kernel.qwen4_ngram_hash
    p_ng = ROOT / "kernels/ops/embeddings/qwen4_ngram.py"
    _replace_once(
        p_ng,
        """    return (
        contexts.is_cuda
        and contexts.dtype == torch.long
        and contexts.dim() == 2
        and contexts.shape[1] == _QWEN4_NGRAM_SIZE
        and contexts.is_contiguous()
        and multipliers.is_cuda
        and multipliers.dtype == torch.long
        and multipliers.numel() == _QWEN4_NGRAM_SIZE
        and vocab_sizes.is_cuda
        and vocab_sizes.dtype == torch.long
        and vocab_sizes.numel() == _QWEN4_NGRAM_HEADS
        and offsets.is_cuda
        and offsets.dtype == torch.long
        and offsets.numel() == _QWEN4_NGRAM_HEADS
    )""",
        """    return (
        (contexts.is_cuda or contexts.is_xpu)
        and contexts.dtype == torch.long
        and contexts.dim() == 2
        and contexts.shape[1] == _QWEN4_NGRAM_SIZE
        and contexts.is_contiguous()
        and multipliers.device == contexts.device
        and multipliers.dtype == torch.long
        and multipliers.numel() == _QWEN4_NGRAM_SIZE
        and vocab_sizes.device == contexts.device
        and vocab_sizes.dtype == torch.long
        and vocab_sizes.numel() == _QWEN4_NGRAM_HEADS
        and offsets.device == contexts.device
        and offsets.dtype == torch.long
        and offsets.numel() == _QWEN4_NGRAM_HEADS
    )""",
        "XPU: Enable can_fuse_qwen4_ngram_hash on XPU",
    )
    _replace_once(
        p_ng,
        """    if not can_fuse_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets):
        raise ValueError("unsupported input for fused Qwen4 PLE N-gram hash")
    output = torch.empty(""",
        """    if not can_fuse_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets):
        raise ValueError("unsupported input for fused Qwen4 PLE N-gram hash")
    if contexts.is_xpu:
        import sgl_kernel
        return sgl_kernel.qwen4_ngram_hash(
            contexts, multipliers, vocab_sizes, offsets, int(eos_token_id)
        )
    output = torch.empty(""",
        "XPU: Dispatch fused_qwen4_ngram_hash to native Xe20 SYCL kernel",
    )

    # 2. qwen4_gate.py -> route XPU to native Xe20 SYCL sgl_kernel.qwen4_gate_{value,reduce}
    p_gt = ROOT / "kernels/ops/elementwise/qwen4_gate.py"
    _replace_once(
        p_gt,
        """        gate.is_cuda
        and gate.dtype == torch.bfloat16
        and gate.dim() == 3
        and gate.shape[1:] == (_QWEN4_HC_COUNT, 1)
        and gate.is_contiguous()
        and value.is_cuda""",
        """        (gate.is_cuda or gate.is_xpu)
        and gate.dtype == torch.bfloat16
        and gate.dim() == 3
        and gate.shape[1:] == (_QWEN4_HC_COUNT, 1)
        and gate.is_contiguous()
        and value.device == gate.device""",
        "XPU: Enable can_fuse_qwen4_gate_value on XPU",
    )
    _replace_once(
        p_gt,
        """    if not can_fuse_qwen4_gate_value(gate, value):
        raise ValueError("unsupported input for fused Qwen4 PLE gate/value")
    output = torch.empty(""",
        """    if not can_fuse_qwen4_gate_value(gate, value):
        raise ValueError("unsupported input for fused Qwen4 PLE gate/value")
    if gate.is_xpu:
        import sgl_kernel
        return sgl_kernel.qwen4_gate_value(gate, value)
    output = torch.empty(""",
        "XPU: Dispatch fused_qwen4_gate_value to native Xe20 SYCL kernel",
    )
    _replace_once(
        p_gt,
        """def can_fuse_qwen4_gate_reduce(key, query, value):
    return (
        key.is_cuda""",
        """def can_fuse_qwen4_gate_reduce(key, query, value):
    return (
        (key.is_cuda or key.is_xpu)""",
        "XPU: Enable can_fuse_qwen4_gate_reduce on XPU",
    )
    _replace_once(
        p_gt,
        """    if not can_fuse_qwen4_gate_reduce(key, query, value):
        raise ValueError("unsupported input for Qwen4 PLE gate reduction")
    output = torch.empty_like(key)""",
        """    if not can_fuse_qwen4_gate_reduce(key, query, value):
        raise ValueError("unsupported input for Qwen4 PLE gate reduction")
    if key.is_xpu:
        import sgl_kernel
        return sgl_kernel.qwen4_gate_reduce(key, query, value)
    output = torch.empty_like(key)""",
        "XPU: Dispatch fused_qwen4_gate_reduce to native Xe20 SYCL kernel",
    )

    # 3. qwen4_short_conv.py -> route XPU state/verify to native SYCL, varlen to Triton
    p_sc = ROOT / "kernels/ops/mamba/qwen4_short_conv.py"
    _replace_once(
        p_sc,
        """        state.is_cuda
        and state.dtype in (torch.bfloat16, torch.float16)
        and state.dim() == 3
        and state.is_contiguous()
        and 0 < state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and state_indices.is_cuda
        and state_indices.dtype == torch.long
        and state_indices.dim() == 1
        and state_indices.is_contiguous()
        and x.is_cuda""",
        """        (state.is_cuda or state.is_xpu)
        and state.dtype in (torch.bfloat16, torch.float16)
        and state.dim() == 3
        and state.is_contiguous()
        and 0 < state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and state_indices.device == state.device
        and state_indices.dtype == torch.long
        and state_indices.dim() == 1
        and state_indices.is_contiguous()
        and x.device == state.device""",
        "XPU: Enable can_fuse_qwen4_short_conv_state on XPU",
    )
    _replace_once(
        p_sc,
        """    if not can_fuse_qwen4_short_conv_state(state, state_indices, x):
        raise ValueError("unsupported input for fused Qwen4 short-conv state")
    state_len = state.shape[2]""",
        """    if not can_fuse_qwen4_short_conv_state(state, state_indices, x):
        raise ValueError("unsupported input for fused Qwen4 short-conv state")
    if state.is_xpu:
        import sgl_kernel
        return sgl_kernel.qwen4_short_conv_state(state, state_indices, x)
    state_len = state.shape[2]""",
        "XPU: Dispatch fused_qwen4_short_conv_state to native Xe20 SYCL kernel",
    )
    _replace_once(
        p_sc,
        """    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and weight.device == x.device""",
        """    return (
        (x.is_cuda or x.is_xpu)
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and weight.device == x.device""",
        "XPU: Enable Triton can_fuse_qwen4_varlen_conv on XPU",
    )
    _replace_once(
        p_sc,
        """    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and residual.shape == x.shape""",
        """    return (
        (x.is_cuda or x.is_xpu)
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and residual.shape == x.shape""",
        "XPU: Enable can_fuse_qwen4_verify_conv on XPU",
    )
    _replace_once(
        p_sc,
        """def fused_qwen4_verify_conv(
    x, residual, weight, state, state_indices, valid, width, dilation, intermediate
):""",
        """def fused_qwen4_verify_conv(
    x, residual, weight, state, state_indices, valid, width, dilation, intermediate
):
    if x.is_xpu:
        import sgl_kernel
        return sgl_kernel.qwen4_verify_conv(
            x, residual, weight, state, state_indices, valid, width, dilation, intermediate
        )""",
        "XPU: Dispatch fused_qwen4_verify_conv to native Xe20 SYCL kernel",
    )


def patch_qsa_xpu() -> None:
    # 1. qsa/graph_metadata.py: enable Triton on XPU + widen pending ring stride to RATIO*4 (fixes #51009 & unlocks DFlash2 block_size=8)
    p_gm = ROOT / "srt/layers/attention/qsa/graph_metadata.py"
    _replace_once(
        p_gm,
        '    return torch.device(device).type == "cuda" and isinstance(pool, QSATokenToKVPool)',
        '    return torch.device(device).type in ("cuda", "xpu") and isinstance(pool, QSATokenToKVPool)',
        "XPU: Enable Triton QSA graph metadata kernels on XPU",
    )
    _replace_once(
        p_gm,
        """        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RATIO + (current % RATIO).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RATIO + (member % RATIO).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))""",
        """        RING_STRIDE: tl.constexpr = RATIO * 4
        tl.store(logical_positions_ptr + row, current)
        tl.store(
            state_slots_ptr + row,
            req * RING_STRIDE + (current % RING_STRIDE).to(tl.int64),
        )
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RING_STRIDE + (member % RING_STRIDE).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))""",
        "QSA Ring Widen: Use RING_STRIDE=RATIO*4 (16) in graph_metadata.py (fixes #51009 & unlocks DFlash2 block_size=8)",
    )

    # 1b. qsa/metadata.py + qsa_kv_pool.py: widen pending ring to 4*compress_ratio (16 slots/req)
    p_md = ROOT / "srt/layers/attention/qsa/metadata.py"
    _replace_once(
        p_md,
        """    slots = requests * compress_ratio + positions % compress_ratio
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        slots = torch.where(pending, slots, positions % compress_ratio)
    return slots""",
        """    ring_stride = compress_ratio * 4
    slots = requests * ring_stride + positions % ring_stride
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        slots = torch.where(pending, slots, positions % ring_stride)
    return slots""",
        "QSA Ring Widen: Widen build_pending_ring_slots to compress_ratio*4",
    )
    _replace_once(
        p_md,
        "    return requests[:, None] * compress_ratio + positions % compress_ratio",
        "    ring_stride = compress_ratio * 4\n    return requests[:, None] * ring_stride + positions % ring_stride",
        "QSA Ring Widen: Widen build_group_ring_slots to compress_ratio*4",
    )

    p_pool = ROOT / "srt/mem_cache/qsa_kv_pool.py"
    _replace_once(
        p_pool,
        "        ring_slots = self.qsa_num_request_slots * self.qsa_compress_ratio",
        "        self.qsa_ring_stride = self.qsa_compress_ratio * 4\n        ring_slots = self.qsa_num_request_slots * self.qsa_ring_stride",
        "QSA Ring Widen: Allocate 4*compress_ratio pending ring slots per request",
    )

    # 2. qsa/kernel.py: zero-sync vectorized qsa_fast_topk + Triton expand_qsa_block_indices on XPU
    p_k = ROOT / "srt/layers/attention/qsa/kernel.py"
    _replace_once(
        p_k,
        "    # CPU/reference path mirrors the CUDA operator's fixed-width, relative output.",
        """    if logits.is_xpu:
        # Graph-safe zero-sync vectorized top-k on XPU: logits outside [starts, ends)
        # are already masked to -inf by qsa_mqa_{prefill,decode}.
        cols = logits.shape[1]
        k_eff = min(topk, cols)
        if k_eff == 0:
            return torch.full(
                (logits.shape[0], topk), -1, dtype=torch.int32, device=logits.device
            )
        _, idx = torch.topk(logits, k_eff, dim=-1)
        rel = idx.to(torch.int32) - starts[:, None]
        rank = torch.arange(k_eff, device=logits.device, dtype=torch.int32)[None, :]
        valid = rank < lengths[:, None]
        rel = torch.where(valid, rel, -1)
        if k_eff < topk:
            out = torch.full(
                (logits.shape[0], topk), -1, dtype=torch.int32, device=logits.device
            )
            out[:, :k_eff] = rel
            return out
        return rel

    # CPU/reference path mirrors the CUDA operator's fixed-width, relative output.""",
        "XPU: Zero-sync graph-safe vectorized qsa_fast_topk on XPU",
    )
    _replace_once(
        p_k,
        "    if block_indices.is_cuda:\n",
        "    if block_indices.is_cuda or block_indices.is_xpu:\n",
        "XPU: Enable Triton expand_qsa_block_indices on XPU",
    )

    # 3. qsa/sparse_attn.py: fix torch.cuda.get_device_name(0) on XPU
    p_sa = ROOT / "srt/layers/attention/qsa/sparse_attn.py"
    _replace_once(
        p_sa,
        '    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS',
        '    table = _H20_CONFIGS if (torch.cuda.is_available() and "H20" in torch.cuda.get_device_name(0)) else _L20_CONFIGS',
        "XPU: Guard torch.cuda.get_device_name(0) in qsa/sparse_attn.py",
    )

    # 4. qwen_sparse_attn_backend.py: unlock Triton prefill, Triton packed decode/verify, GPU graph metadata, and block_size=8 ring limit
    p_qb = ROOT / "srt/layers/attention/qwen_sparse_attn_backend.py"
    _replace_once(
        p_qb,
        """        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        if draft_tokens > self.compress_ratio:""",
        """        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        max_draft_tokens = self.compress_ratio * 3
        if draft_tokens > max_draft_tokens:""",
        "QSA Ring Widen: Allow up to 3*compress_ratio (12) draft tokens for DFlash2 block_size=8",
    )
    _replace_once(
        p_qb,
        "        return seq_lens.is_cuda and supports_graph_metadata_kernels(",
        "        return (seq_lens.is_cuda or seq_lens.is_xpu) and supports_graph_metadata_kernels(",
        "XPU: Enable GPU graph metadata replay in QwenSparseAttnBackend",
    )
    _replace_once(
        p_qb,
        """        if _is_npu or not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)""",
        """        if _is_npu or not (q.is_cuda or q.is_xpu):
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)""",
        "XPU: Enable Triton QSA extend/prefill in QwenSparseAttnBackend",
    )
    _replace_once(
        p_qb,
        """        if _is_npu or not q.is_cuda:
            slots = self._logical_to_physical(topk_indices, metadata)
            if _is_npu:""",
        """        if _is_npu or not (q.is_cuda or q.is_xpu):
            slots = self._logical_to_physical(topk_indices, metadata)
            if _is_npu:""",
        "XPU: Enable Triton QSA paged decode/verify in QwenSparseAttnBackend",
    )
    _replace_once(
        p_qb,
        "        if is_hip():\n            relative_indices = torch.arange(",
        "        if is_hip() or q.is_xpu:\n            relative_indices = torch.arange(",
        "XPU: Route QSA decode/verify to graph-safe sparse_gqa_packed_decode_triton",
    )

    # 5. qsa/mqa.py: fused XPU Triton QSA MQA decode (36-40x faster, -8.9ms/step @ 131K) & prefill (zero 64K/131K OOM)
    p_mqa = ROOT / "srt/layers/attention/qsa/mqa.py"
    triton_mqa_code = '''
import triton
import triton.language as tl


@triton.jit
def _xpu_qsa_mqa_decode_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    ctx_lens_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kd,
    stride_ptb,
    stride_ptp,
    stride_ob,
    stride_on,
    inv_scale,
    max_model_len,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_BLK: tl.constexpr,
):
    b = tl.program_id(0)
    pid_blk = tl.program_id(1)
    cl = tl.load(ctx_lens_ptr + b)
    base_page = pid_blk * PAGES_PER_BLK
    base_pos = base_page * PAGE_SIZE
    if base_pos >= cl or base_pos >= max_model_len:
        return

    d_offs = tl.arange(0, D)
    s_offs = tl.arange(0, PAGE_SIZE)

    for p_i in tl.static_range(PAGES_PER_BLK):
        page_idx = base_page + p_i
        pos = page_idx * PAGE_SIZE + s_offs
        if (page_idx * PAGE_SIZE < cl) and (page_idx * PAGE_SIZE < max_model_len):
            phys_page = tl.load(
                page_table_ptr + b * stride_ptb + page_idx * stride_ptp
            )
            phys_page = tl.maximum(phys_page, 0)
            k_ptrs = (
                k_cache_ptr
                + phys_page * stride_kp
                + s_offs[:, None] * stride_ks
                + d_offs[None, :] * stride_kd
            )
            k_blk = tl.load(k_ptrs).to(tl.float32)
            acc = tl.zeros((PAGE_SIZE,), dtype=tl.float32)
            for h in tl.static_range(H):
                q_vec = tl.load(
                    q_ptr + b * stride_qb + h * stride_qh + d_offs * stride_qd
                ).to(tl.float32)
                dot = tl.sum(k_blk * q_vec[None, :], axis=1)
                acc += tl.maximum(dot, 0.0)
            acc = acc * inv_scale
            mask = (pos < cl) & (pos < max_model_len)
            acc = tl.where(mask, acc, float("-inf"))
            tl.store(
                out_ptr + b * stride_ob + pos * stride_on,
                acc,
                mask=(pos < max_model_len),
            )


def triton_xpu_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    B, H, D = q.shape
    page_size = k_cache.shape[1]
    total_pages = min(page_table.shape[1], (max_model_len + page_size - 1) // page_size)
    logits = torch.full(
        (B, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    if B == 0 or total_pages == 0 or max_model_len == 0:
        return logits
    inv_scale = 1.0 / float(score_scale or math.sqrt(D))
    k_flat = k_cache[:, :, 0, :]
    pt = page_table if page_table.device == q.device else page_table.to(q.device)
    cl = context_lens if context_lens.device == q.device else context_lens.to(q.device)
    pages_per_blk = 4
    grid = (B, triton.cdiv(total_pages, pages_per_blk))
    _xpu_qsa_mqa_decode_kernel[grid](
        q,
        k_flat,
        pt,
        cl,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_flat.stride(0),
        k_flat.stride(1),
        k_flat.stride(2),
        pt.stride(0),
        pt.stride(1),
        logits.stride(0),
        logits.stride(1),
        inv_scale,
        max_model_len,
        H=H,
        D=D,
        PAGE_SIZE=page_size,
        PAGES_PER_BLK=pages_per_blk,
        num_warps=4,
    )
    return logits


@triton.jit
def _xpu_qsa_mqa_prefill_kernel(
    q_ptr,
    k_ptr,
    rs_ptr,
    re_ptr,
    out_ptr,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kd,
    stride_om,
    stride_on,
    inv_scale,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    rs = tl.load(rs_ptr + m_offs, mask=m_mask, other=N)
    re = tl.load(re_ptr + m_offs, mask=m_mask, other=0)
    min_rs = tl.min(rs, axis=0)
    max_re = tl.max(re, axis=0)
    n_start = pid_n * BLOCK_N
    n_end = n_start + BLOCK_N
    if n_end <= min_rs or n_start >= max_re:
        return

    d_offs = tl.arange(0, D)
    k_blk = tl.load(
        k_ptr + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd,
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    kt_blk = tl.trans(k_blk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for h in tl.static_range(H):
        q_blk = tl.load(
            q_ptr
            + m_offs[:, None] * stride_qm
            + h * stride_qh
            + d_offs[None, :] * stride_qd,
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        dot = tl.dot(q_blk, kt_blk, out_dtype=tl.float32)
        acc += tl.maximum(dot, 0.0)

    acc = acc * inv_scale
    valid = (n_offs[None, :] >= rs[:, None]) & (n_offs[None, :] < re[:, None])
    acc = tl.where(valid, acc, float("-inf"))
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def triton_xpu_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    M, H, D = q.shape
    N = k.shape[0]
    logits = torch.full((M, N), -float("inf"), dtype=torch.float32, device=q.device)
    if M == 0 or N == 0:
        return logits
    inv_scale = 1.0 / float(score_scale or math.sqrt(D))
    k_flat = k[:, 0, :]
    rs = row_starts.to(q.device, dtype=torch.int32).contiguous()
    re = row_ends.to(q.device, dtype=torch.int32).contiguous()
    BLOCK_M, BLOCK_N = 32, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _xpu_qsa_mqa_prefill_kernel[grid](
        q,
        k_flat,
        rs,
        re,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_flat.stride(0),
        k_flat.stride(1),
        logits.stride(0),
        logits.stride(1),
        inv_scale,
        M,
        N,
        H=H,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return logits


def qsa_mqa_prefill('''
    _replace_once(
        p_mqa,
        "\ndef qsa_mqa_prefill(",
        triton_mqa_code,
        "XPU QSA MQA: Add fused Triton triton_xpu_qsa_mqa_{decode,prefill} kernels",
    )
    _replace_once(
        p_mqa,
        """    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)""",
        """    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    if q.is_xpu and k.ndim == 3 and k.shape[1] == 1 and (q.shape[-1] & (q.shape[-1] - 1)) == 0:
        return triton_xpu_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)""",
        "XPU QSA MQA: Route XPU prefill to fused Triton triton_xpu_qsa_mqa_prefill",
    )
    _replace_once(
        p_mqa,
        """    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )""",
        """    if (
        q.is_xpu
        and k_cache.ndim == 4
        and k_cache.shape[2] == 1
        and (q.shape[-1] & (q.shape[-1] - 1)) == 0
        and (k_cache.shape[1] & (k_cache.shape[1] - 1)) == 0
    ):
        return triton_xpu_qsa_mqa_decode(
            q, k_cache, page_table, context_lens, max_model_len, score_scale
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )""",
        "XPU QSA MQA: Route XPU decode/verify to fused Triton triton_xpu_qsa_mqa_decode",
    )
    _replace_once(
        p_qb,
        "        if forward_batch.seq_lens.is_cuda and self.attn_backends:",
        "        if (forward_batch.seq_lens.is_cuda or forward_batch.seq_lens.is_xpu) and self.attn_backends:",
        "XPU: Enable GPU graph metadata replay in QwenSparseMultiStepDraftBackend (batch)",
    )
    _replace_once(
        p_qb,
        "                if forward_batch.seq_lens.is_cuda\n",
        "                if (forward_batch.seq_lens.is_cuda or forward_batch.seq_lens.is_xpu)\n",
        "XPU: Enable GPU graph metadata replay in QwenSparseMultiStepDraftBackend (per-step)",
    )


def patch_autoround_and_sycl_w4a16_moe() -> None:
    # 1. auto_round.py: VL prefix normalization (model.layers.* -> model.language_model.layers.*, .self_attn)
    p_ar = ROOT / "srt/layers/quantization/auto_round.py"
    _replace_once(
        p_ar,
        """        # 1. Exact match from config
        if self.extra_config and layer_name in self.extra_config:
            return get_config(layer_name)

        # 2. Determine whether layer should be quantized
        quantized = not isinstance(layer, ParallelLMHead)
        if self.block_name_to_quantize:
            quantized = any(
                layer_name.startswith(name) for name in self.block_name_to_quantize
            )""",
        """        # Build HF checkpoint alias candidates for VL models where SGLang strips
        # `language_model.` or `.self_attn.` (e.g. Qwen4Exp / Qwen3VL).
        _alias_names = [layer_name]
        if layer_name.startswith("model.layers."):
            _lm = "model.language_model." + layer_name[len("model."):]
            _alias_names.append(_lm)
            # SGLang strips `.self_attn` from Qwen4Exp attention projections.
            _parts = _lm.split(".")
            if len(_parts) >= 5 and _parts[4] in ("qkv_proj", "o_proj", "indexer"):
                _sa = ".".join(_parts[:4] + ["self_attn"] + _parts[4:])
                _alias_names.append(_sa)
                if _parts[4] == "qkv_proj":
                    _alias_names.append(".".join(_parts[:4] + ["self_attn", "q_proj"]))
        elif layer_name.startswith("visual."):
            _alias_names.append("model." + layer_name)

        # 1. Exact match from config (check layer_name and HF aliases)
        if self.extra_config:
            for _cand in _alias_names:
                if _cand in self.extra_config:
                    return get_config(_cand)

        # 2. Determine whether layer should be quantized
        quantized = not isinstance(layer, ParallelLMHead)
        if self.block_name_to_quantize:
            _blocks = (
                [s.strip() for s in self.block_name_to_quantize.split(",") if s.strip()]
                if isinstance(self.block_name_to_quantize, str)
                else list(self.block_name_to_quantize)
            )
            quantized = any(
                _cand.startswith(name)
                for _cand in _alias_names
                for name in _blocks
            )""",
        "AutoRound: Normalize Qwen4-VL prefixes for extra_config and block_name_to_quantize",
    )
    _replace_once(
        p_ar,
        """        # 5. Fallback or try a regular expression match
        return get_config(layer_name, quantized)""",
        """        # 5. Fallback or try a regular expression match across layer_name + HF aliases
        for _cand in _alias_names:
            _res = get_config(_cand, quantized)
            if _res != (
                self.weight_bits if quantized else 16,
                self.group_size if quantized else -1,
                self.sym if quantized else True,
            ):
                return _res
        return get_config(layer_name, quantized)""",
        "AutoRound: Match regex extra_config across HF aliases",
    )

    # 2. moe_wna16.py: Native Xe20 SYCL XMX DPAS INT4 W4A16 MoE (`moe_grouped_mm_nt_xe20_w4a16`)
    p_moe = ROOT / "srt/layers/quantization/moe_wna16.py"
    _replace_once(
        p_moe,
        "from sglang.srt.utils import get_device_capability",
        "import os\nfrom sglang.srt.utils import get_device_capability, is_xpu",
        "XPU W4A16 MoE: Import os and is_xpu in moe_wna16.py",
    )
    _replace_once(
        p_moe,
        """    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)""",
        """    def _use_xpu_sycl_w4a16(self) -> bool:
        return (
            is_xpu()
            and self.quant_config.weight_bits == 4
            and not self.quant_config.has_zp
            and os.environ.get("B70_QWEN4_SYCL_W4A16_MOE", "1") == "1"
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._use_xpu_sycl_w4a16():
            # Convert symmetric GPTQ unsigned 4-bit `(code - 8)` to exact two's-complement
            # signed 4-bit `[-8..7]` in-place so `moe_grouped_mm_nt_xe20_w4a16(..., w_zp=None)`
            # needs zero extra VRAM and zero zero-point bandwidth.
            if not getattr(layer, "_xpu_sycl_w4a16_xor_done", False):
                layer.w13_qweight.data.bitwise_xor_(0x88)
                layer.w2_qweight.data.bitwise_xor_(0x88)
                layer._xpu_sycl_w4a16_xor_done = True

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)""",
        "XPU W4A16 MoE: Add load-time 0x88 XOR for native Xe20 SYCL W4A16 MoE",
    )
    _replace_once(
        p_moe,
        """    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)""",
        """    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        if self._use_xpu_sycl_w4a16():
            from sgl_kernel import fused_experts as sgl_fused_experts
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
            from sglang.srt.layers.moe.utils import route_dropped_experts_to_local

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights, topk_ids=topk_ids
            )
            out = sgl_fused_experts(
                dispatch_output.hidden_states,
                layer.w13_qweight,
                layer.w2_qweight,
                topk_weights,
                topk_ids,
                inplace=self.moe_runner_config.inplace,
                activation=self.moe_runner_config.activation,
                use_int4_w4a16=True,
                w1_scale=layer.w13_scales,
                w2_scale=layer.w2_scales,
                w1_zp=None,
                w2_zp=None,
                no_combine=self.moe_runner_config.no_combine,
                routed_scaling_factor=self.moe_runner_config.routed_scaling_factor,
            )
            return StandardCombineInput(hidden_states=out)

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)""",
        "XPU W4A16 MoE: Dispatch symmetric INT4 MoE to native Xe20 SYCL GroupGemmW4A16Xe20",
    )


def main() -> None:
    patch_fp4_rope_fake_quant()
    patch_qwen4_config()
    patch_hf_transformers()
    patch_serving_chat_and_parsers()
    patch_qwen3_5_and_overrides()
    patch_qwen4_exp_model()
    patch_qwen4_xpu_kernels()
    patch_qsa_xpu()
    patch_autoround_and_sycl_w4a16_moe()
    print("[SUCCESS] All Qwen4 + DFlash2 + Xe20 SYCL/Triton XPU patches applied cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
