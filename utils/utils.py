import os
import logging
import errno
import numpy as np
import torch

import shutil
from pathlib import Path


def get_sorted_directories(base_path: str) -> list[Path]:
    """Get all subdirectories sorted by their numeric name."""
    base = Path(base_path)
    dirs = [d for d in base.iterdir() if d.is_dir()]
    # Sort by numeric value of directory name
    return sorted(dirs, key=lambda x: int(x.name))


def is_multiple_of_eval_epoch(name: str, eval_epoch: int = 50) -> bool:
    """Check if directory name is a multiple of evaluation."""
    try:
        num = int(name)
        return num % eval_epoch == 0
    except ValueError:
        return False


def get_last_non_multiple_of_eval_epoch(dirs: list[Path], eval_epoch = 50) -> Path | None:
    """Get the last directory that is NOT a multiple of evaluation."""
    non_multiples = [d for d in dirs if not is_multiple_of_eval_epoch(d.name, eval_epoch)]
    return non_multiples[-1] if non_multiples else None


def clean_directories(base_path: str, dry_run: bool = True, eval_every_n_epoch: int = 50) -> None:
    import re
    """
    Clean up directories keeping:
    - First 2 directories
    - The Last directory
    - The last non-multiple-of-eval directory
    - The directory of the epoch in the checkpoint
    
    Args:
        base_path: Path to the parent directory
        dry_run: If True, only print what would be deleted without actually deleting
    """
    epoch = torch.load(f"{base_path[:-12]}/checkpoint_best.pth.tar")["epoch"] if os.path.exists(f"{base_path[:-12]}/checkpoint_best.pth.tar") else 0
    base = Path(base_path)
    
    if not base.exists():

        return
    
    dirs = get_sorted_directories(base_path)
    
    if not dirs:

        return
    
    
    # Determine which directories to keep
    dirs_to_keep = set()
    
    # First 3 directories
    if len(dirs) >= 1:
        dirs_to_keep.add(dirs.pop(0).name)
    if len(dirs) >= 2:
        dirs_to_keep.add(dirs.pop(0).name)
    if len(dirs) >= 3:
        dirs_to_keep.add(dirs.pop(0).name)
    
    # Last Directory
    dirs_to_keep.add(dirs.pop(-1).name)
    
    # Last non-multiple of evaluation epoch
    last_non_multiple = get_last_non_multiple_of_eval_epoch(dirs, eval_every_n_epoch)
    if last_non_multiple:
        dirs_to_keep.add(last_non_multiple.name)
    # Directory of the checkpoint epoch
    padding_length = next((len(d) for d in dirs_to_keep if d and d.isdigit()), None)
    dirs_to_keep.add(str(epoch).zfill(padding_length))
    dirs_to_keep = list(dirs_to_keep)
    dirs_to_keep.sort()
    # Directories to delete
    dirs_to_delete = [d for d in dirs if d.name not in dirs_to_keep]
    

    dirs_to_write = {}
    for dir in dirs_to_keep:
        for d in Path(f"{base_path}/{dir}").iterdir():
            if str(d).rsplit("/", 1)[-1] not in dirs_to_write.keys():
                    dirs_to_write[str(d).rsplit("/", 1)[-1]] = []
            if Path(f"{base_path}/{dir}").is_dir():
                dirs_to_write[str(d).rsplit("/", 1)[-1]].append(dir)

    if dry_run:
        print(f"DRY RUN: {len(dirs_to_delete)} directories would be deleted.")
        print("Run with dry_run=False to actually delete them.")
    else:
        for d in dirs_to_delete:
            shutil.rmtree(d)
        try:
            embeddings_file_path = f"{base_path}/projector_config.pbtxt"
            with open(embeddings_file_path, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"✗ Error: Embeddings file not found at '{embeddings_file_path}'")
            return

        output_lines = []
        for exp, nums in dirs_to_write.items():
            for num in nums:
                output_lines.append('embeddings {\n')
                output_lines.append(f'  tensor_name: "{exp}:{num}"\n')
                output_lines.append(f'  metadata_path: "{num}/{exp}/metadata.tsv"\n')
                output_lines.append(f'  tensor_path: "{num}/{exp}/tensors.tsv"\n')
                output_lines.append("}\n")

        with open(embeddings_file_path, 'w') as f:
            f.writelines(output_lines)

def mkdir_if_missing(directory):
    if directory == None or directory == "None" or directory == "":
        return
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, logger, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix
        self.logger = logger

    def update(self, meters):
        self.meters.append(meters)
        
    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        self.logger.log('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

class Logger:
    def __init__(self, version, verbose=1, file_path="./", use_tensorboard=True, file_name='log',
                 delete_files=False, *, append=False):

        self.verbose = verbose
        self.use_tensorboard = use_tensorboard

        self._name = "Self-Awareness"
        self._version = version
        self.log_dir = os.path.join(file_path)
        self.file_name = file_name
        self.delete_files = delete_files
        self.experiment = None
        self.logger = logging.Logger(f"{self.name}:{os.path.abspath(self.log_dir)}:{self.file_name}",
                                     level=logging.INFO)
        self.logger.propagate = False
        try:
            self._init_logger(append)
        except BaseException:
            self.finalize()
            raise

    @property
    def name(self):
        return self._name

    @property
    def version(self):
        return self._version
        
    def _init_logger(self, append):
        # create file handler
        if self.verbose == 0:
            h = logging.NullHandler()

            # add the handlers to the logger
            self.logger.addHandler(h)
        if self.verbose == 1 or self.verbose >2:
            h = logging.StreamHandler()
            h.setLevel(logging.INFO)
            # set file formatter
            fmt = "[%(asctime)s]: %(message)s"
            formatter = logging.Formatter(fmt, datefmt="%m-%d %H:%M:%S")
            h.setFormatter(formatter)

            # add the handlers to the logger
            self.logger.addHandler(h)
        if self.verbose >= 2:
            mkdir_if_missing(self.log_dir)
            h = logging.FileHandler(os.path.join(self.log_dir, f"{self.file_name}.txt"),
                                    mode="a" if append else "w", encoding="utf-8")
            h.setLevel(logging.INFO)
            # set file formatter
            fmt = "[%(asctime)s]: %(message)s"
            formatter = logging.Formatter(fmt, datefmt="%m-%d %H:%M:%S")
            h.setFormatter(formatter)

            # add the handlers to the logger
            self.logger.addHandler(h)

        # add tensorboard handler
        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                raise ImportError(
                    'Please run "pip install future tensorboard" to install '
                    "the dependencies to use torch.utils.tensorboard "
                    "(applicable to PyTorch 1.1 or higher)"
                ) from None
            self.log(
                "Using Tensorboard, logs will be saved in {}".format(self.log_dir)
            )
            self.experiment_dir = os.path.join(self.log_dir, "tensorboard")
            self.experiment = SummaryWriter(log_dir=self.experiment_dir)
        self.init_tensorboard_functions()
            
    def init_tensorboard_functions(self):
        if self.use_tensorboard:
            self.add_histogram = self._add_histogram
            self.log_metrics = self._log_metrics
            self.scalar_summary = self._scalar_summary
            self.metrics_summary = self._metrics_summary
            self.add_figure = self._add_figure

            self.pr_curv = self._pr_curv
            self.add_graph = self._add_graph
            self.add_embedding = self._add_embedding
        else:
            self.add_histogram = self._do_nothing
            self.log_metrics = self._do_nothing
            self.scalar_summary = self._do_nothing
            self.metrics_summary = self._do_nothing
            self.add_figure = self._do_nothing

            self.pr_curv = self._do_nothing
            self.add_graph = self._do_nothing
            self.add_embedding = self._do_nothing

    def warn(self, string):
        self.logger.warning(string)

    def error(self, string):
        self.logger.error(string)

    def info(self, string):
        self.logger.info(string)

    def log(self, string):
        self.logger.info(string)

    def dump_cfg(self, cfg_node):
        with open(os.path.join(self.log_dir, "train_cfg.yml"), "w") as f:
            cfg_node.dump(stream=f)
    
    def log_hyperparams(self, params):
        string = "\nhyperparams: \n"
        for key, value in params.items():
            string += f"\t{key} : {value}\n"
        self.info(string)

    def _log_metrics(self, metrics, step):
        self.logger.info(f"Val_metrics: {metrics}")
        for k, v in metrics.items():
            self.experiment.add_scalars("Val_metrics/" + k, {"Val": v}, step)

    def _add_histogram(self, phase, tag, data, step):
        self.experiment.add_histogram(f'{phase}/{tag}', data, step)

    def _scalar_summary(self, phase, tag, value, step):
        self.experiment.add_scalar(f'{phase}/{tag}', value, step)

    def _metrics_summary(self, phase, metrics, step):
        for metric, value in metrics.items():
            self.scalar_summary(phase, metric, value, step)
            
    def _add_figure(self, tag, figure, step):
        self.experiment.add_figure(tag, figure, step)

    def _add_embedding(self, tag, vertices, labels, step):
        if vertices.ndim == 3:
            vertices = vertices.mean(dim=-1)
        self.experiment.add_embedding(mat=vertices, metadata=labels, tag=tag, global_step=step)

    def _pr_curv(self, tag, labels, propabilites, step):
        self.experiment.add_pr_curve(tag, labels, propabilites, step)

    def _add_graph(self, model, input_to_model):
        self.experiment.add_graph(model, input_to_model, False, False)

    def resume_from(self, completed_epoch):
        """Hide stale scalar steps when replaying work after a checkpoint."""
        if self.use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.experiment.close()
            self.experiment = SummaryWriter(log_dir=self.experiment_dir,
                                            purge_step=completed_epoch + 1)

    def finalize(self, eval_every_n_epoch: int = 50):
        if self.logger.disabled:
            return
        self.logger.disabled = True
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()
        if self.experiment is not None:
            self.experiment.flush()
            self.experiment.close()
            if self.delete_files:
                clean_directories(self.experiment_dir, dry_run=False, eval_every_n_epoch=eval_every_n_epoch)
        
    def timer(self, method, *args):
        torch.cuda.synchronize()
        start_time = time.time()

        output = method(*args)

        torch.cuda.synchronize()
        end_time = time.time()
        time = end_time - start_time

        self.log(f'[{method.__name__}] time: {time:.4f} sencods')
        return output

    def _do_nothing(self, *args, **kwargs):
        pass

def find_target(arrays):
    result = []
    for arr in arrays:
        non_zero = arr[arr != 0]
        result.append(non_zero[0] if len(non_zero) > 0 else 0)
    return np.array(result).astype(int)

def clean_checkpoint(model_checkpoint, save_path=None, checkpoint=None):
    change_flag = False
    keys = list(model_checkpoint.keys())
    for key in keys:
        if "residual" in key and not("residual.layers" in key):
            change_flag = True
            model_checkpoint[key[:27]+"layers"+key[26:]] = model_checkpoint[key]
            del model_checkpoint[key]
    
    if change_flag and save_path:
        if checkpoint:
            checkpoint["model"]=model_checkpoint
        else:
            checkpoint=model_checkpoint
        torch.save(checkpoint, save_path)
    return model_checkpoint