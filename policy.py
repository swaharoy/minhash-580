"""Task-level reuse: answer an incoming task from a verified record when it is the same item.

Decision for one task:
  1. LSH search (K=2, L=64) on the task's free text proposes candidates.
  2. Validation: the task's key fields must equal the candidate's after normalisation. These
     are the rules each dataset publishes in env/INSTRUCTIONS.md ("Validation" section).
  3. Estimated Jaccard must reach the dataset's threshold, calibrated from env/history.jsonl
     (see calibrate): above every field-equal history pair with a different answer, and never
     below the LSH design point FLOOR. A schema with no key fields never reuses: without a
     validity check, similarity alone is not safe.
  4. Consistency: if the candidates that pass disagree on the answer, do not reuse.

The index starts from env/history.jsonl. Newly solved tasks are added by the caller with
add(), only after their answer passed verification. Nothing here reads hidden/ or MANIFEST.json.
"""

import json
import math
import os
import re
from dataclasses import dataclass

import minhash

K, L = 2, 64

# Threshold calibration (leave-one-out on history.jsonl, done once per task shape):
FLOOR = 0.2                                              # LSH design point: near pairs (J ~ 0.2)
SE_MARGIN = 2 * math.sqrt(0.25 / minhash.NUM_HASHES)     # two standard errors of the estimate
NEVER = math.inf                                         # threshold that disables reuse

_ID_FIELDS = {"tid", "seq", "hid"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

# docs: identifier pattern and status classes as published in docs/env/INSTRUCTIONS.md, scanned
# in this order; the first class found decides. Release notes have no status word.
_DOC_ID = re.compile(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
_DOC_STATUS = [("approved", r"approv|authori[sz]"), ("rejected", r"reject|declin"),
               ("request", r"request|pending"), ("resolved", r"resolv|closed"),
               ("open", r"ongoing|under\s+investigation"), ("final", r"effective|in\s+force"),
               ("draft", r"draft|for\s+comment")]
_DOC_STATUS = [(name, re.compile(r"\b(?:%s)" % words, re.IGNORECASE)) for name, words in _DOC_STATUS]


@dataclass
class Decision:
    answer: dict
    source: str          # hid or tid of the record whose answer is reused
    similarity: float    # estimated Jaccard
    schema: str


def norm(value):
    """Compare values on lowercase letters and digits: 'E-1042' == 'e1042', None == ''."""
    return "" if value is None else re.sub(r"[^a-z0-9]", "", str(value).lower())


def schema_of(record):
    """(schema name, key fields, text fields), recognised from the record's fields."""
    if "scenario" in record and "kind" in record:
        return "corpus", ("scenario", "kind", "target"), ("subject", "body")
    if {"product", "error_code", "platform"} <= set(record):
        return "tickets", ("product", "error_code", "platform"), ("subject", "body")
    if "title" in record and _DOC_ID.search(record["title"]):
        return "docs", (), ("title", "body")
    text = tuple(f for f, v in record.items() if isinstance(v, str) and len(v) > 80)
    keys = tuple(f for f, v in record.items()
                 if f not in _ID_FIELDS and f not in text and _scalar(v) and not _DATE.match(str(v)))
    return "generic", keys, text


def key_of(record, schema):
    """The validation key: normalised key fields (docs: identifier and status class)."""
    name, fields, _ = schema
    if name == "docs":
        text = "%s\n%s" % (record.get("title", ""), record.get("body", ""))
        found = _DOC_ID.search(text)
        status = next((cls for cls, pattern in _DOC_STATUS if pattern.search(text)), "none")
        return (found.group(0).upper() if found else "", status)
    return tuple(norm(record.get(f)) for f in fields)


def text_of(record, schema):
    return "\n".join(str(record.get(f) or "") for f in schema[2])


def history_answer(record, task, schema):
    """The verified answer of a history record: its `answer`, else its fields the task lacks."""
    if "answer" in record:
        return record["answer"]
    answer = {f: v for f, v in record.items()
              if f not in task and f not in _ID_FIELDS and not _DATE.match(str(v))}
    if schema[0] == "docs":
        answer["duplicate_of"] = record["hid"]   # a docs answer names the matched record
    return answer


def _scalar(value):
    return value is None or isinstance(value, (str, int, float, bool))


def same_answer(a, b):
    """Answers agree; docs `duplicate_of` names the matched record itself, so it is not compared."""
    strip = lambda x: {k: v for k, v in x.items() if k != "duplicate_of"}  # noqa: E731
    return json.dumps(strip(a), sort_keys=True) == json.dumps(strip(b), sort_keys=True)


class TaskPolicy:
    """MinHash index of verified records plus the reuse decision."""

    def __init__(self, env_dir, threshold=None, k=K, l=L):
        self.fixed = threshold       # a fixed threshold overrides calibration (threshold sweeps)
        self.hasher = minhash.MinHasher()
        self.index = minhash.LSHIndex(k, l)
        self.records = {}            # id -> (record, verified answer or None for history)
        self.history = []
        self.calibrations = {}       # task field names -> calibrate() result
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    self.history.append(record)
                    self._insert(record["hid"], record, None)

    def _insert(self, record_id, record, answer):
        self.records[record_id] = (record, answer)
        self.index.insert(record_id, self.hasher.text_signature(text_of(record, schema_of(record))))

    def add(self, task, answer):
        """Index a solved task. Call only after its answer passed verification."""
        if task["tid"] not in self.records:
            self._insert(task["tid"], task, dict(answer))

    def matches(self, task, exclude=None):
        """Field-valid candidates, [(similarity, id, answer)], best first (no threshold applied)."""
        schema = schema_of(task)
        key = key_of(task, schema)
        sig = self.hasher.text_signature(text_of(task, schema))
        found = []
        for similarity, record_id in self.index.query(sig):
            record, answer = self.records[record_id]
            if record_id != exclude and key_of(record, schema) == key:
                found.append((similarity, record_id,
                              answer if answer is not None else history_answer(record, task, schema)))
        return found

    def calibrate(self, task):
        """Leave-one-out on history only: each record, shaped like `task`, is looked up against
        the others. Field-valid candidates with the same answer are 'right', with a different
        answer 'wrong' (hard negatives). Threshold = max wrong + SE_MARGIN, at least FLOOR;
        NEVER if the schema has no key fields or no threshold <= 1 separates the wrong pairs."""
        fields = tuple(sorted(task))
        if fields not in self.calibrations:
            schema = schema_of(task)
            right, wrong = [], []
            for record in self.history:
                shaped = {f: record[f] for f in fields if f in record}
                shaped["tid"] = record["hid"]
                own = history_answer(record, shaped, schema_of(shaped))
                for similarity, record_id, answer in self.matches(shaped, exclude=record["hid"]):
                    if self.records[record_id][1] is not None:
                        continue             # a solved task added later: not history
                    (right if same_answer(answer, own) else wrong).append(similarity)
            threshold = max([FLOOR] + [w + SE_MARGIN for w in wrong])
            if (schema[0] != "docs" and not schema[1]) or threshold > 1:
                threshold = NEVER
            keys = ["identifier", "status"] if schema[0] == "docs" else list(schema[1])
            self.calibrations[fields] = {"schema": schema[0], "keys": keys, "threshold": threshold,
                                         "right": right, "wrong": wrong}
        return self.calibrations[fields]

    def threshold(self, task):
        return self.fixed if self.fixed is not None else self.calibrate(task)["threshold"]

    def lookup(self, task, exclude=None):
        """A Decision to reuse a verified answer, or None to run the agent."""
        name = schema_of(task)[0]
        threshold = self.threshold(task)
        passing = [m for m in self.matches(task, exclude) if m[0] >= threshold]
        if not passing:
            return None
        answers = {json.dumps(answer, sort_keys=True) for _, _, answer in passing}
        if len(answers) > 1:
            return None              # verified records disagree: not safe to reuse
        similarity, record_id, answer = passing[0]
        return Decision(dict(answer), record_id, similarity, name)
