"""Shared NAB and official UCR data, in chronological order."""
import os
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlretrieve
import zipfile

import numpy as np
import pandas as pd

def local_path(folder):
    path = Path(folder).resolve()
    # Some Windows Python builds still impose MAX_PATH on nested exports.
    if os.name == 'nt' and not str(path).startswith('\\\\'):
        return Path('\\\\?\\' + str(path))
    return path


ROOT = local_path(Path(__file__).parent)
REF = ROOT / 'reference'
RAW = ROOT / 'data/raw'
mapping = pd.read_csv(REF / 'ucr_name_map.csv')
if len(mapping) != 203 or any(mapping[col].nunique() != 203 for col in ('official_id', 'cst_name')):
    raise ValueError("Expected a one-to-one map for 203 UCR series")
CST = dict(zip(mapping.official_id, mapping.cst_name))

def fetch(path, url, digest=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        urlretrieve(url, tmp)
        if digest and hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError('Unexpected download: ' + url)
        tmp.replace(path)
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Check the cached file: ' + str(path))
    return path

NAB_ROOT = RAW / 'NAB'
NAB_URL = 'https://raw.githubusercontent.com/numenta/NAB/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/'


def nab_series(full=True):
    def nab_file(name):
        return fetch(NAB_ROOT / name, NAB_URL + name)
    labels = json.loads(nab_file('labels/combined_windows.json').read_text(encoding='utf8'))
    names = sorted(labels) if full else [
        'artificialWithAnomaly/art_daily_jumpsup.csv',
        'realKnownCause/nyc_taxi.csv',
        'artificialNoAnomaly/art_daily_small_noise.csv']
    for name in names:
        if '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        frame = pd.read_csv(nab_file('data/' + name))
        times = pd.to_datetime(frame.timestamp, format='mixed')
        y = np.zeros(len(frame), dtype=int)
        for start, end in labels[name]:
            y[times.between(pd.Timestamp(start), pd.Timestamp(end))] = 1
        # Match the prepared CSV round trip used by the project scripts.
        x = pd.read_csv(io.StringIO(frame[['value']].to_csv(index=False))).value.to_numpy(float)
        yield name, x, y, len(x)*30//100, len(x)//2

UCR_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
UCR_ZIP_SHA256 = "ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4"
UCR_MEMBER = re.compile(r"(?:^|/)UCR_Anomaly_FullData/(\d{3})_UCR_Anomaly_(.+)_(\d+)_(\d+)_(\d+)\.txt$")

def parse_ucr_member(member: str, raw: bytes):
    """File name NNN_UCR_Anomaly_<name>_<trainEnd>_<begin>_<end>.txt. The first trainEnd points
    are anomaly-free training data; begin..end is the anomaly, 1-based and inclusive."""
    match = UCR_MEMBER.search(member)
    if match is None:
        raise ValueError(f"Not a UCR series file: {member}")
    number, name, train_end, begin, end = match.group(1), match.group(2), *map(int, match.groups()[2:])
    value = np.array(raw.decode("ascii").split(), dtype=np.float64)  # 9 files store all values on one line
    if not len(value) or not np.isfinite(value).all():
        raise ValueError(f"Nonfinite or empty values in {member}")
    if not train_end < begin <= end <= len(value):
        raise ValueError(f"Anomaly must lie inside the test part: {member}")
    label = np.zeros(len(value), dtype=np.int8)
    label[begin - 1:end] = 1
    meta = {"series_id": f"{number}_{name}", "file": member.rsplit("/", 1)[-1], "train_end": train_end,
            "anomaly_begin_1based": begin, "anomaly_end_1based": end}
    return meta, value, label

def ucr_series(full=True):
    path = fetch(RAW / 'UCR_official' / UCR_URL.split('/')[-1], UCR_URL, UCR_ZIP_SHA256)
    with zipfile.ZipFile(path) as archive:
        files = sorted(f for f in archive.namelist() if UCR_MEMBER.search(f))
        assert len(files) == 250
        for f in files:
            if not full and UCR_MEMBER.search(f)[1] not in ('141', '144'):
                continue
            meta, x, y = parse_ucr_member(f, archive.read(f))
            end = meta['train_end']
            yield meta['series_id'], x, y, int(.8*end), end

def series(dataset, full=True):
    if dataset == 'NAB':
        yield from nab_series(full)
    elif dataset == 'UCR':
        yield from ucr_series(full)
    else:
        raise ValueError(dataset)


def kan_inputs(dataset, full=True):
    for sid, x, y, a, b in series(dataset, full):
        if dataset == 'NAB' or sid in CST:
            yield sid, x, y, a, b
