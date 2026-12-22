"""Notebook setup, paths and result display."""

import csv
import gc
import html
import json
from pathlib import Path
import platform
import sys
import traceback

import torch

ROOT = Path(__file__).resolve().parent


def select_device(device="auto"):
    """Resolve the requested PyTorch device.
    
    Parameters
    ----------
    device : {"auto", "cpu", "mps", "cuda"}, optional
        Requested backend. "auto" selects CUDA, then MPS, then CPU, in that
        order of availability. Default is "auto".
    
    Returns
    -------
    selected : torch.device
        Available device. An explicitly requested unavailable device raises
        ValueError.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError("Choose auto, cpu, mps or cuda.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this kernel; select cpu or a compatible kernel.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this kernel; select another device.")
    return torch.device(device)


def setup(part, device="auto"):
    """Check assignment materials and print the active environment.
    
    Parameters
    ----------
    part : {1, 2, 3}
        Assignment part whose data and model files must be present.
    device : {"auto", "cpu", "mps", "cuda"}, optional
        Requested backend. "auto" selects CUDA, then MPS, then CPU.
        Default is "auto"; Part One passes "cpu" explicitly.
    
    Returns
    -------
    root : pathlib.Path
        Project code directory, resolved from this module's location.
    selected_device : str
        Available backend name: "cpu", "mps" or "cuda".
    
    Raises
    ------
    FileNotFoundError
        If required materials are missing from data/ or model/.
    ValueError
        If the device name is invalid or explicitly requested but unavailable.
    
    Notes
    -----
    Sets PyTorch to four CPU threads. This function checks the environment;
    it does not install packages or download materials.
    """
    selected = select_device(device)
    torch.set_num_threads(4)
    print(f"Python: {sys.executable}\nVersion: {platform.python_version()}\nPyTorch: {torch.__version__}\nDevice: {selected}\nProject: {ROOT}")
    files = {
        1: ["data/TinyStoriesV2-GPT4-train.txt", "data/eval.txt"],
        2: ["data/TinyStoriesV2-GPT4-train.txt", "data/TinyStoriesV2-GPT4-valid.txt",
            "data/pretraining/reference_tokenizer.json", "data/pretraining/splits.json"],
        3: ["model/gpt2_pretrained.pt", "model/gpt2_tokenizer/encoder.json",
            "model/gpt2_tokenizer/vocab.bpe", "data/posttraining/sft/sft_train.json",
            "data/posttraining/sft/sft_test.json",
            "data/posttraining/rm-static/data/train-00000-of-00001-2a1df75c6bce91ab.parquet",
            "data/posttraining/rm-static/data/test-00000-of-00001-8c7c51afc6d45980.parquet"],
    }[part]
    missing = [name for name in files if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Extract hw3_data_model.zip into code/ before continuing. Missing: " + ", ".join(missing))
    return ROOT, str(selected)


def release_device_memory():
    """Release unused tensors and cached device memory.
    
    Returns
    -------
    None
        Clears stopped traceback frames after an interrupt, collects unused
        objects and releases available MPS/CUDA allocator caches.
    """
    interrupted = sys.exc_info()[1]
    if isinstance(interrupted, KeyboardInterrupt):
        # Release tensors held by the interrupted cell's traceback.
        traceback.clear_frames(interrupted.__traceback__)
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def require_new_output(path):
    """Check that a training output directory has no existing results.
    
    Parameters
    ----------
    path : str or pathlib.Path
        Proposed output directory, either absent or empty.
    
    Returns
    -------
    output_dir : pathlib.Path
        Validated path. The directory is not created here.
    
    Raises
    ------
    FileExistsError
        If the directory already contains files.
    """
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} already contains results. Choose a new RUN_NAME or use the view-results cells.")
    return path


def show_table(path):
    """Display a CSV table in the notebook.
    
    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with a header row and optional data rows.
    
    Returns
    -------
    None
        Displays an HTML table. Numeric display uses six significant digits;
        the CSV file is not changed.
    """
    from IPython.display import HTML, display
    with Path(path).open(newline="", encoding="utf-8") as source:
        rows = list(csv.reader(source))
    if not rows:
        raise ValueError(f"Empty results table: {path}")
    rows[0] = [value.replace("_", " ") for value in rows[0]]
    for values in rows[1:]:
        for i, value in enumerate(values):
            try:
                if "." in value or "e" in value.lower():
                    values[i] = f"{float(value):.6g}"
            except ValueError:
                pass
    def row(values, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(value)}</{tag}>" for value in values) + "</tr>"
    display(HTML('<div style="overflow-x:auto"><table style="width:100%;font-size:12px">' + row(rows[0], "th") + "".join(row(r, "td") for r in rows[1:]) + "</table></div>"))


def show_token_examples(path):
    """Display text, tokens and decoded results in the notebook.
    
    Parameters
    ----------
    path : str or pathlib.Path
        JSON file containing a list of dictionaries returned by inspect_text.
    
    Returns
    -------
    None
        Displays token labels, IDs, decoded text and round-trip checks.
    """
    from IPython.display import HTML, display
    for example in json.loads(Path(path).read_text(encoding="utf-8")):
        chips = []
        for token, token_id, raw in zip(example["token_display"], example["token_ids"], example["token_bytes_hex"]):
            title = html.escape(f"ID: {token_id}; UTF-8 bytes: {raw}")
            label = html.escape(json.dumps(token, ensure_ascii=False))
            chips.append(f'<span title="{title}" style="display:inline-block;margin:2px;padding:3px 6px;border:1px solid #b6c8d8;border-radius:4px;font-family:monospace">{label}</span>')
        ids = html.escape(", ".join(map(str, example["token_ids"])))
        display(HTML(f'<p><strong>Text:</strong> {html.escape(example["text"])}</p>'
                     + '<div>' + ''.join(chips) + '</div>'
                     + f'<p style="overflow-wrap:anywhere"><strong>Token IDs:</strong> {ids}</p>'
                     + f'<p><strong>Decoded:</strong> {html.escape(example["decoded"])}</p>'
                     + f'<p><strong>Exact round-trip:</strong> {example["roundtrip_ok"]}</p>'))


def show_image(path):
    """Display a saved image in the notebook.
    
    Parameters
    ----------
    path : str or pathlib.Path
        Image file to display, such as a saved PNG learning curve.
    
    Returns
    -------
    None
        Displays the image without changing the file.
    """
    from IPython.display import Image, display
    display(Image(filename=str(path)))


def show_generations(path):
    """Print saved generated text in the notebook.
    
    Parameters
    ----------
    path : str or pathlib.Path
        JSON file with a responses list (Part Three) or a text field (Part Two).
    
    Returns
    -------
    None
        Prints the saved responses in order.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for index, text in enumerate(data.get("responses", [data.get("text", "")]), 1):
        print(f"Response {index}\n{text}\n")


def output_files(path):
    """List saved result files under an experiment directory.
    
    Parameters
    ----------
    path : str or pathlib.Path
        Experiment directory to search recursively.
    
    Returns
    -------
    None
        Prints file paths, excluding .pt checkpoints and .tmp files.
    """
    path = Path(path)
    for item in sorted(path.rglob("*")):
        if item.is_file() and item.suffix not in (".pt", ".tmp"):
            print(item.relative_to(ROOT) if item.is_relative_to(ROOT) else item)
