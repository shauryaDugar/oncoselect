"""Read evaluation outputs and prepared inputs from a directory or run archive."""

from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from oncoselect.data import OMICS


@contextmanager
def open_result(path: Path, name: str):
    if path.is_dir():
        file = path / name
        if file.exists():
            with file.open("rb") as stream:
                yield stream
        else:
            with gzip.open(file.with_suffix(file.suffix + ".gz"), "rb") as stream:
                yield stream
    else:
        with ZipFile(path) as archive, archive.open(name) as stream:
            yield stream


def read_json(path: Path, name: str):
    with open_result(path, name) as stream:
        return json.load(stream)


@contextmanager
def prepared_data(path: Path, evaluation: Path):
    if path.is_dir():
        if read_json(path, "source_manifest.json") != read_json(evaluation, "evaluation/source_manifest.json"):
            raise ValueError("The prepared inputs and archived evaluation use different data sources")
        yield path
        return

    with ZipFile(path) as archive, TemporaryDirectory(prefix="oncoselect-audit-") as folder:
        for name in ("response.csv", "models.csv", "source_manifest.json", *(f"{m}.npz" for m in OMICS)):
            archive.extract(f"data/processed/{name}", folder)
        with prepared_data(Path(folder) / "data/processed", evaluation) as processed:
            yield processed
