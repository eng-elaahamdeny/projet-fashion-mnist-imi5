"""Usage : python src/train.py mlp_adam cnn rnn_lstm   (ou : all)"""
import sys
from common import EXPERIMENTS, run_experiment

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(EXPERIMENTS)
    for n in names:
        run_experiment(n)
