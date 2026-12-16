"""Checksummed result transport through SkyPilot's supported log download API."""
import base64
import gzip
import hashlib
import json
import re


def frames(result, request_id):
  data = gzip.compress(json.dumps(result).encode(), mtime=0)
  encoded = base64.b64encode(data).decode()
  chunks = [encoded[i:i + 4096] for i in range(0, len(encoded), 4096)]
  yield f"MKRESULT {request_id} BEGIN {len(chunks)} {hashlib.sha256(data).hexdigest()}"
  for index, chunk in enumerate(chunks):
    yield f"MKRESULT {request_id} CHUNK {index} {chunk}"
  yield f"MKRESULT {request_id} END"


def decode(text, request_id):
  text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
  prefix = re.escape(f"MKRESULT {request_id} ")
  begin = re.findall(prefix + r"BEGIN (\d+) ([0-9a-f]{64})", text)
  if not begin or not re.search(prefix + r"END", text):
    raise ValueError("Incomplete remote result; download logs again, do not resubmit")
  if len(set(begin)) != 1:
    raise ValueError("Conflicting result envelopes")
  count, digest = begin[0]
  chunks = {}
  for index, chunk in re.findall(prefix + r"CHUNK (\d+) ([A-Za-z0-9+/=]+)", text):
    index = int(index)
    if index in chunks and chunks[index] != chunk:
      raise ValueError("Conflicting result chunks")
    chunks[index] = chunk
  if set(chunks) != set(range(int(count))):
    raise ValueError("Missing remote result chunks; no automatic resubmission")
  data = base64.b64decode(''.join(chunks[i] for i in range(int(count))), validate=True)
  if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError("Remote result checksum mismatch")
  result = json.loads(gzip.decompress(data))
  if result['request_id'] != request_id:
    raise ValueError("Remote result belongs to another request")
  return result
