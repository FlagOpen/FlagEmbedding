import logging
import os
import re
from copy import copy
from functools import partial
from typing import Optional

import torch
from transformers.utils import SAFE_WEIGHTS_NAME, WEIGHTS_NAME

from FlagEmbedding.abc.finetune.reranker import AbsRerankerTrainer
from .modeling import CrossEncoderModel

logger = logging.getLogger(__name__)


class EncoderOnlyRerankerTrainer(AbsRerankerTrainer):
    """
    Trainer class for encoder only base reranker models.
    """

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if model is not None or not isinstance(self.model, CrossEncoderModel):
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        # CrossEncoderModel.save_pretrained writes the underlying classifier's
        # state dict without the wrapper's "model." prefix.
        classifier = self.model.model
        if hasattr(classifier, "register_load_state_dict_pre_hook"):
            hook = classifier.register_load_state_dict_pre_hook(self._restore_layer_norm_keys)
        else:
            # Before PyTorch 2.5 the pre-hook is registered without the module argument.
            hook = classifier._register_load_state_dict_pre_hook(
                partial(self._restore_layer_norm_keys, classifier)
            )
        args = self.args
        self._resume_sources = {}
        try:
            # Older encoder trainers saved safetensors even when the 4.x flag was
            # disabled. Use the only available file without changing future saves.
            if (
                getattr(args, "save_safetensors", True) is False
                and os.path.isfile(os.path.join(resume_from_checkpoint, SAFE_WEIGHTS_NAME))
                and not os.path.isfile(os.path.join(resume_from_checkpoint, WEIGHTS_NAME))
            ):
                self.args = copy(args)
                self.args.save_safetensors = True
            return super()._load_from_checkpoint(resume_from_checkpoint, model=classifier)
        finally:
            self.args = args
            hook.remove()
            del self._resume_sources

    def _restore_layer_norm_keys(self, module, state_dict, prefix, *args):
        # Trainer calls load_state_dict directly, bypassing from_pretrained's
        # conversion of legacy LayerNorm names.
        aliases = {}
        for name, layer in module.named_modules():
            if not isinstance(layer, torch.nn.LayerNorm):
                continue
            for old, new in (("gamma", "weight"), ("beta", "bias")):
                source = f"{prefix}{name}.{old}"
                target = f"{prefix}{name}.{new}"
                if source in state_dict and getattr(layer, new) is not None:
                    aliases[source] = target

        # The hook runs once per shard. Never let shard order decide which
        # spelling of a parameter wins, even when the two names are in different files.
        for source in list(state_dict):
            target = aliases.get(source, source)
            if target in self._resume_sources:
                raise RuntimeError(
                    f"Conflicting reranker checkpoint keys for {target}: "
                    f"{self._resume_sources[target]} and {source}"
                )
            self._resume_sources[target] = source
            if source != target:
                state_dict[target] = state_dict.pop(source)

    def _issue_warnings_after_load(self, load_result):
        sources = getattr(self, "_resume_sources", None)
        if sources is None:
            return super()._issue_warnings_after_load(load_result)

        # Transformers derives sharded missing keys from the index. Also check
        # the tensors actually seen, preserving any errors reported by the model.
        classifier = self.model.model
        state = classifier.state_dict(keep_vars=True)
        missing = set(load_result.missing_keys) | (state.keys() - sources.keys())
        for target, source in sources.items():
            if source != target and source in load_result.unexpected_keys:
                load_result.unexpected_keys.remove(source)
                missing.discard(target)

        if missing:
            # keep_vars preserves identity for parameters saved under one tied name.
            loaded = {id(value) for key, value in state.items() if key not in missing}
            ignored = getattr(classifier, "_keys_to_ignore_on_save", None) or ()
            patterns = getattr(classifier, "_keys_to_ignore_on_load_missing", None) or ()
            missing = {
                key for key in missing
                if (key not in state or id(state[key]) not in loaded)
                and key not in ignored
                and not any(re.search(pattern, key) for pattern in patterns)
            }
        load_result.missing_keys[:] = sorted(missing)
        if load_result.missing_keys:
            raise RuntimeError(f"Missing reranker checkpoint keys: {load_result.missing_keys}")
        return super()._issue_warnings_after_load(load_result)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """Save the model to directory.

        Args:
            output_dir (Optional[str], optional): Output directory to save the model. Defaults to ``None``.

        Raises:
            NotImplementedError
        """
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)
        # Save a trained model and configuration using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        if not hasattr(self.model, 'save_pretrained'):
            raise NotImplementedError(f'MODEL {self.model.__class__.__name__} ' f'does not support save_pretrained interface')
        if isinstance(self.model, CrossEncoderModel) and hasattr(self.args, "save_safetensors"):
            self.model.save_pretrained(output_dir, safe_serialization=self.args.save_safetensors)
        else:
            self.model.save_pretrained(output_dir)
        self._save_processing_class(output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
