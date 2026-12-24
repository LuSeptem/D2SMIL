"""PyTorch runtime settings shared by training and evaluation."""
import torch


def configure_torch():
    torch.manual_seed(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
