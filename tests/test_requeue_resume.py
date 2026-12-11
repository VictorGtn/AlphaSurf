import os
import tempfile
from unittest import TestCase

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from alphasurf.tasks.pinder_pair.pl_model import PinderPairModule
from alphasurf.utils.batch_sampler import AtomBudgetBatchSampler

SEED = 2024
SIZES = np.random.RandomState(0).randint(100, 1000, size=120).tolist()
VAL_SIZE = 24


def make_sampler(seed=SEED):
    return AtomBudgetBatchSampler(sizes=SIZES, max_atoms=3000, seed=seed)


class _Interrupted(Exception):
    pass


class _ToyDataset(Dataset):
    def __init__(self, n=len(SIZES)):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor([i, np.random.randint(1 << 30)])


class _ToyModule(pl.LightningModule):
    on_train_epoch_start = PinderPairModule.on_train_epoch_start
    lr_scheduler_step = PinderPairModule.lr_scheduler_step

    def __init__(self, cfg, stop_at=None, stop_val_at=None, ckpt=None):
        super().__init__()
        self.save_hyperparameters()
        self.lin = torch.nn.Linear(1, 1)
        self.rows = []
        self.val_counts = {}

    def training_step(self, batch, batch_idx):
        self.rows.append(
            (self.current_epoch, batch_idx, batch[:, 0].tolist(), torch.rand(1).item())
        )
        return self.lin(batch[:, :1].float()).sum() * 0

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.hparams.stop_at == (self.current_epoch, batch_idx):
            # Same as the SIGUSR1 handler: save mid-epoch, then the job dies.
            self.trainer.save_checkpoint(self.hparams.ckpt)
            raise _Interrupted

    def on_validation_epoch_start(self):
        self._val_seen = [0, 0]

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        if self.trainer.sanity_checking:
            return
        self._val_seen[dataloader_idx] += len(batch)
        if self.hparams.stop_val_at == (self.current_epoch, dataloader_idx, batch_idx):
            self.trainer.save_checkpoint(self.hparams.ckpt)
            raise _Interrupted

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.val_counts[self.current_epoch] = tuple(self._val_seen)

    def on_train_end(self):
        self.scheduler_steps = self.lr_schedulers().last_epoch

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}]


def _fit(stop_at=None, stop_val_at=None, ckpt=None, resume=None):
    pl.seed_everything(SEED, workers=True)
    model = _ToyModule(
        OmegaConf.create({"seed": SEED}), stop_at=stop_at, stop_val_at=stop_val_at, ckpt=ckpt
    )
    loader = DataLoader(
        _ToyDataset(), batch_sampler=make_sampler(), num_workers=2, persistent_workers=True
    )
    trainer = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    try:
        # Two eval loaders, like PINDER's val and test_val.
        val_loaders = [DataLoader(_ToyDataset(VAL_SIZE), batch_size=4) for _ in range(2)]
        trainer.fit(model, loader, val_loaders, ckpt_path=resume)
    except _Interrupted:
        pass
    return model


def _epoch(rows, epoch):
    return [row for row in rows if row[0] == epoch]


class BatchSamplerEpochTest(TestCase):
    def test_order_depends_only_on_seed_and_epoch(self):
        a, b = make_sampler(), make_sampler()
        a.set_epoch(3)
        b.set_epoch(3)
        self.assertEqual(list(a), list(b))
        b.set_epoch(4)
        self.assertNotEqual(list(a), list(b))

    def test_consecutive_seeds_do_not_share_shifted_epochs(self):
        a, b = make_sampler(SEED), make_sampler(SEED + 1)
        a.set_epoch(1)
        b.set_epoch(0)
        self.assertNotEqual(list(a), list(b))

    def test_skip_holds_for_the_epoch_and_clears_on_set_epoch(self):
        sampler = make_sampler()
        sampler.set_epoch(2)
        full = list(sampler)
        sampler.skip_batches = 5
        self.assertEqual(list(sampler), full[5:])
        self.assertEqual(list(sampler), full[5:])
        sampler.set_epoch(2)
        self.assertEqual(list(sampler), full)


class RequeueResumeTest(TestCase):
    def test_resumed_run_finishes_the_interrupted_epoch_and_continues_unchanged(self):
        reference = _fit()
        ckpt = os.path.join(tempfile.mkdtemp(), "hpc_ckpt_1.ckpt")
        before = _fit(stop_at=(1, 4), ckpt=ckpt).rows
        after = _fit(resume=ckpt)

        self.assertEqual(before, reference.rows[: len(before)])
        resumed = _epoch(after.rows, 1)
        self.assertEqual(resumed[0][1], 4)
        self.assertEqual(
            [row[2] for row in resumed], [row[2] for row in _epoch(reference.rows, 1)][4:]
        )
        self.assertEqual(_epoch(after.rows, 2), _epoch(reference.rows, 2))
        self.assertEqual(after.scheduler_steps, reference.scheduler_steps)

    def test_interrupted_validation_reruns_in_full(self):
        reference = _fit()
        for loader_idx in (0, 1):
            ckpt = os.path.join(tempfile.mkdtemp(), "hpc_ckpt_1.ckpt")
            _fit(stop_val_at=(1, loader_idx, 2), ckpt=ckpt)
            after = _fit(resume=ckpt)

            self.assertEqual(after.val_counts[1], (VAL_SIZE, VAL_SIZE))
            self.assertEqual(_epoch(after.rows, 1), [])
            self.assertEqual(_epoch(after.rows, 2), _epoch(reference.rows, 2))
            self.assertEqual(after.scheduler_steps, reference.scheduler_steps)
