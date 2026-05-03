import hydra
import torch
from omegaconf import DictConfig

from trainer import Trainer


@hydra.main(config_path="../config", config_name="trainer")
def main(cfg: DictConfig):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
