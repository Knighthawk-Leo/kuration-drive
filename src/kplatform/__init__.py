"""kuration-drive platform: multi-user ingest -> health -> dataset builder, on distributed workers.

  api      FastAPI: auth, REST, WebSocket (kplatform.api)
  agent    one per host: claims queued jobs that fit free capacity, starts a worker container each
  worker   python -m kplatform.worker <job_id>: runs one task (kplatform.tasks), then exits

State lives in Postgres, the job queue and live events in Redis, files under STORAGE_ROOT.
"""
