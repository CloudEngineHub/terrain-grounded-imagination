"""Train a Terrain Grounded Imagination policy for the Unitree G1 in 3D (the defaults are the full recipe; see
src/tgi_g1_3d/training/config.py for the options).

    python scripts/train.py --log_dir logs/<run_name> [options]
"""

from tgi_g1_3d.training.config import parse_args


def main():
    cfg = parse_args()  # before torch and Isaac Lab are imported
    from tgi_g1_3d.training.trainer import Trainer

    Trainer(cfg).run()


if __name__ == "__main__":
    main()
