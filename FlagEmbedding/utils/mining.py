import json


def parse_mining_record(line: str) -> dict:
    """Read a JSONL record, treating a single positive or negative string as one passage."""
    record = json.loads(line)
    for key in ("pos", "neg"):
        if isinstance(record.get(key), str):
            record[key] = [record[key]]
    return record
