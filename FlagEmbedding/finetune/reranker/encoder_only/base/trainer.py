import os
import torch
import logging
from typing import Optional

from FlagEmbedding.abc.finetune.reranker import AbsRerankerTrainer
from .modeling import CrossEncoderModel

logger = logging.getLogger(__name__)


def _restore_layer_norm_keys(module, state_dict, prefix, *args):
    # Some Transformers versions export LayerNorm parameters as gamma/beta.
    # Trainer uses load_state_dict directly, bypassing from_pretrained's conversion.
    for name, layer in module.named_modules():
        if not isinstance(layer, torch.nn.LayerNorm):
            continue
        for old, new in (("gamma", "weight"), ("beta", "bias")):
            source = f"{prefix}{name}.{old}"
            target = f"{prefix}{name}.{new}"
            if source in state_dict and target not in state_dict and getattr(layer, new) is not None:
                state_dict[target] = state_dict.pop(source)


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
        hook = classifier.register_load_state_dict_pre_hook(_restore_layer_norm_keys)
        try:
            return super()._load_from_checkpoint(resume_from_checkpoint, model=classifier)
        finally:
            hook.remove()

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
        else:
            self.model.save_pretrained(output_dir)
        self._save_processing_class(output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
