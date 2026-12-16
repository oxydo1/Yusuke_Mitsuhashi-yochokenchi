import json
from pathlib import Path

import numpy as np
import pandas as pd

#pd.datetimeに変換するカラム
TIME_COLUMNS = (
    'time', 'available_at', 'decision_time', 'label_available_at',
    'action_available_at', 'exit_time', 'trigger_time',
)

def read_table(path):
    table = pd.read_csv(path, float_precision='round_trip')
    for name in TIME_COLUMNS:
        if name in table:
            table[name] = pd.to_datetime(table[name], utc=True, format='mixed')
    return table

def json_records(table):
    records = []
    for row in table.to_dict('records'):
        converted = {}
        for key, value in row.items():
            if pd.isna(value):
                converted[key] = None
            elif isinstance(value, pd.Timestamp):
                converted[key] = value.isoformat()
            elif isinstance(value, np.generic):
                converted[key] = value.item()
            else:
                converted[key] = value
        records.append(converted)
    return records

def write_json(path, record):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)