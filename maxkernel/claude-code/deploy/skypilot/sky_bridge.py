"""Run SkyPilot SDK in the user's existing SkyPilot Python, separate from JAX."""
import json
import sys
from functools import partial
from pathlib import Path


def main():
  import sky
  from sky.client import common
  operation, input_file, output_file = sys.argv[1:]
  # The SDK's upload logger defaults to ~/sky_logs, outside the agent sandbox.
  # This bridge is a separate process: keep its logs inside the request ledger.
  log_root = Path(output_file).absolute().parent / 'sky_logs'
  common.FILE_UPLOAD_LOGS_DIR = str(log_root / 'file_uploads')
  # SDK 0.14 captures the download default at import time and does not forward
  # jobs.download_logs(local_dir) to this local extraction helper.
  common.download_logs_from_api_server = partial(
      common.download_logs_from_api_server, local_machine_prefix=str(log_root))
  args = json.loads(Path(input_file).read_text())
  if operation == 'launch':
    task = sky.Task.from_yaml(args['yaml'])
    request = sky.jobs.launch(task, name=args['name'], pool=args['pool'])
    result = {'request_id': str(request)}
  elif operation == 'resolve':
    ids, _ = sky.get(args['request_id'])
    if len(ids or []) != 1:
      raise ValueError('Expected exactly one hardware job ID')
    result = {'job_id': int(ids[0])}
  elif operation == 'status':
    rows = sky.get(sky.jobs.queue(refresh=False, job_ids=[args['job_id']]))
    if not rows:
      raise ValueError('Platform job missing; retain ledger and investigate')
    statuses = [str(getattr(row['status'], 'value', row['status'])) for row in rows]
    result = {'statuses': statuses, 'names': [row.get('job_name') for row in rows]}
  elif operation == 'logs':
    from sky.server import common as server_common
    # The shared-pool job role permits task logs, but not the controller-based
    # bulk download endpoint. Fetch the complete task stream, without following
    # or tail truncation; demand_wire validates completeness before accepting it.
    directory = Path(args['directory'])
    directory.mkdir(parents=True, exist_ok=True)
    # Shared-pool task logs disappear after terminal completion. Persistent
    # TPU_OUTPUT_DIR files remain available via the documented platform API.
    response = server_common.make_authenticated_request(
        'GET', f'/tpu/jobs/{args["job_id"]}/files/result.json', stream=True, timeout=(15, 180))
    if response.status_code == 200:
      result_file = directory / f'job-{args["job_id"]}-result.json'
      temporary = result_file.with_suffix('.partial')
      with temporary.open('wb') as stream:
        for chunk in response.iter_content(1024 * 1024):
          stream.write(chunk)
      temporary.replace(result_file)
      response.close()
      Path(output_file).write_text(json.dumps({'paths': [], 'result_path': str(result_file)}))
      return
    response.close()
    log_file = directory / f'job-{args["job_id"]}.log'
    with log_file.open('w') as stream:
      sky.jobs.tail_logs(job_id=args['job_id'], follow=False, controller=False,
                         refresh=False, output_stream=stream)
    result = {'paths': [str(log_file)]}
  elif operation == 'cancel':
    sky.get(sky.jobs.cancel(job_ids=[args['job_id']]))
    result = {'cancel_requested': True}
  else:
    raise ValueError('Unknown bridge operation')
  destination = Path(output_file)
  temporary = destination.with_suffix('.tmp')
  temporary.write_text(json.dumps(result))
  temporary.replace(destination)


if __name__ == '__main__':
  main()
