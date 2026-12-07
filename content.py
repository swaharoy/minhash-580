"""Content-level reuse: fold repeated or near-duplicate tool outputs within one task.

The agent's read_file, bash and grep are replaced (Harness extra_tools override built-ins by
name) with wrappers that run the real tool and then decide what the model receives:

  1. Short output (< MIN_LINES lines)       -> unchanged.
  2. Exact repeat of an output already shown -> a one-line reference to it.
  3. LSH search (K=4, L=32) over number-masked shingles of the earlier outputs of this task;
     matches need estimated Jaccard >= MIN_SIMILARITY.
  4. Exact line diff (difflib, unmasked text) against the most recent match, rendered as a
     zero-context unified diff under a [reuse] header: every differing line appears verbatim,
     deletions included, so numbers, identifiers and configuration changes are never hidden.
  5. Kept only if it is at least MIN_SAVING shorter than the output; otherwise the next most
     recent match is tried (up to MAX_REFERENCES), then the original is returned.

Bundling. The first time a read_file result is folded in a task (the agent is reading a family
of near-duplicate files one by one), the other near-duplicates of that file in the same
directory are appended to the result, each as an exact diff against the file before it, in name
order (up to MAX_BUNDLE_FILES / MAX_BUNDLE_CHARS). A later read of one of them returns a one-line
pointer to the bundle. Every request resends the whole conversation, so the reads (requests)
saved matter more than the characters saved per output.

Every output, folded or not, becomes a reference (its full text is kept here), and the most
recent similar output is preferred: the agent reads files in sequence (v07 then v08) and
assumes "unchanged" means "unchanged since the file it just read". Diffing against an older
file hid a change back to an older value in the pilot (revisions T-5e8199). Masking numbers is
used only to find references ("same text up to the numbers"); the diff always compares exact
text, which is why near-identical logs are found but not folded.
"""

import difflib
import hashlib
import os
import re
import time
from collections import Counter

import minhash
from spartacus.tools import Tool, core_tools

K, L = 4, 32
MIN_SIMILARITY = 0.7
MIN_LINES = 40
MIN_SAVING = 0.3
MAX_REFERENCES = 3        # most recent matches whose exact diff is tried, newest first
WRAPPED = ("read_file", "bash", "grep")
MAX_BUNDLE_FILES = 12     # near-duplicates appended to the first folded read_file of a task
MAX_BUNDLE_CHARS = 20000  # ... and at most this many characters of them

_NUMBERED = re.compile(r"^\d+\t")


class ContentReuse:
    """Per-task store of tool outputs shown to the model, and the wrapped tools that use it."""

    def __init__(self, workdir, min_similarity=MIN_SIMILARITY, min_lines=MIN_LINES,
                 min_saving=MIN_SAVING, bundle=True):
        self.min_similarity, self.min_lines, self.min_saving = min_similarity, min_lines, min_saving
        self.bundle = bundle     # False: the first design (v1), without bundling
        self.hasher = minhash.MinHasher()
        self.index = minhash.LSHIndex(K, L)
        self.shown = {}          # reference id -> (label, content lines)
        self.exact = {}          # sha1 of an output -> label of its first showing
        self.counts = Counter()
        self.chars_in = self.chars_out = 0
        self.seconds = 0.0
        self.workdir = workdir
        self.bundled = False     # one bundle per task, at its first folded read_file
        self._core = {tool.name: tool for tool in core_tools(workdir)}

    def tools(self):
        """The wrapped tools, same names and schemas as the built-ins they replace."""
        return [self._wrap(self._core[name]) for name in WRAPPED]

    def stats(self):
        return {"counts": dict(self.counts), "chars_in": self.chars_in,
                "chars_out": self.chars_out, "seconds": round(self.seconds, 4)}

    def _wrap(self, tool):
        def run(**kwargs):
            output = tool.run(**kwargs)       # a raise propagates; the loop reports it
            return self.process(tool.name, kwargs, output)
        return Tool(tool.name, tool.spec, run)

    def process(self, name, args, output):
        """What the model receives instead of `output` (often `output` itself)."""
        start = time.perf_counter()
        text = str(output)
        result = self._fold(_label(name, args), name, text)
        self.seconds += time.perf_counter() - start
        self.chars_in += len(text)
        self.chars_out += len(result)
        return result

    def _fold(self, label, name, text):
        lines = _content_lines(name, text)
        if len(lines) < self.min_lines:
            self.counts["short"] += 1
            return text
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in self.exact:
            self.counts["exact"] += 1
            return "[reuse] %s is identical to %s shown earlier (%d lines); not repeated." % (
                label, self.exact[digest], len(lines))
        self.exact[digest] = label
        sig = self.hasher.text_signature("\n".join(lines), mask_numbers=True)
        matches = self.index.query(sig, self.min_similarity)
        result = text
        if not matches:
            self.counts["no_match"] += 1
        else:
            # newest first: reference ids grow with time
            for ref_id in sorted((ref_id for _, ref_id in matches), reverse=True)[:MAX_REFERENCES]:
                folded = render(label, lines, *self.shown[ref_id])
                if len(folded) <= (1 - self.min_saving) * len(text):
                    result = folded
                    break
            self.counts["folded" if result is not text else "declined"] += 1
        self._remember(label, lines, sig)
        if self.bundle and result is not text and name == "read_file" and not self.bundled:
            self.bundled = True
            result += self._bundle(label, lines, sig)
        return result

    def _remember(self, label, lines, sig):
        ref_id = len(self.shown)
        self.shown[ref_id] = (label, lines)
        self.index.insert(ref_id, sig)

    def _bundle(self, path, lines, sig):
        """The not yet shown near-duplicates of `path` in its directory, as a chain of exact diffs."""
        folder = os.path.dirname(path)
        try:
            names = sorted(os.listdir(os.path.join(self.workdir, folder)))
        except OSError:
            return ""
        shown = {label for label, _ in self.shown.values()}
        family = minhash.LSHIndex(K, L)
        texts = {}
        for name in names:
            other = os.path.join(folder, name) if folder else name
            if other in shown or not os.path.isfile(os.path.join(self.workdir, other)):
                continue
            text = str(self._core["read_file"].run(path=other))
            other_lines = _content_lines("read_file", text)
            if len(other_lines) < self.min_lines:
                continue
            texts[other] = (text, other_lines)
            family.insert(other, self.hasher.text_signature("\n".join(other_lines), mask_numbers=True))
        members = sorted(key for _, key in family.query(sig, self.min_similarity))
        sections, size = [], 0
        prev_label, prev_lines = path, lines
        for other in members[:MAX_BUNDLE_FILES]:
            text, other_lines = texts[other]
            section = render(other, other_lines, prev_label, prev_lines)
            # not requested, so no "original output" to fall back to: a diff whenever it is shorter
            if len(section) > len(text):
                changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                    None, prev_lines, other_lines, autojunk=False).get_opcodes() if tag != "equal")
                section = "[reuse] %s (%d lines) in full: about %d lines differ from %s:\n%s" % (
                    other, len(other_lines), changed, prev_label, "\n".join(other_lines))
            if size + len(section) > MAX_BUNDLE_CHARS:
                break
            sections.append(section)
            size += len(section)
            self.exact[hashlib.sha1(text.encode("utf-8")).hexdigest()] = (
                "%s (included with %s)" % (other, path))
            self._remember(other, other_lines, family.signatures[other])
            prev_label, prev_lines = other, other_lines
            self.counts["bundled"] += 1
        if not sections:
            return ""
        header = ("\n\n[reuse] Near-duplicates of %s in %s, included so they need not be read "
                  "(each an exact diff against the file before it):" % (path, folder or "."))
        return header + "\n\n" + "\n\n".join(sections)


def render(label, lines, ref_label, ref_lines):
    """Zero-context unified diff of `lines` against `ref_lines` under a [reuse] header."""
    out = ["[reuse] %s (%d lines) = %s except these lines (unified diff: '-' %s, '+' %s):"
           % (label, len(lines), ref_label, ref_label, label)]
    matcher = difflib.SequenceMatcher(None, ref_lines, lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        # standard unified-diff numbering: a zero-length side names the line it follows
        out.append("@@ -%d,%d +%d,%d @@" % (i1 + (i2 > i1), i2 - i1, j1 + (j2 > j1), j2 - j1))
        out.extend("-" + line for line in ref_lines[i1:i2])
        out.extend("+" + line for line in lines[j1:j2])
    return "\n".join(out)


def _content_lines(name, text):
    """Output lines; read_file's `N<TAB>` prefixes are dropped so numbering never differs."""
    lines = text.split("\n")
    if name == "read_file":
        lines = [_NUMBERED.sub("", line, count=1) for line in lines]
    return lines


def _label(name, args):
    """How a reference is named to the model: the file path, or the command that produced it."""
    if name == "read_file":
        return str(args.get("path", "file"))
    if name == "bash":
        return "the output of `%s`" % str(args.get("command", ""))[:80]
    return "the output of grep `%s`" % str(args.get("regex", ""))[:80]
