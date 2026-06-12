// 后端 API 封装
async function jsonOrThrow(res) {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const body = await res.json()
      msg = body.detail || msg
    } catch { /* ignore */ }
    throw new Error(msg)
  }
  return res.json()
}

export function getConfig() {
  return fetch('/api/config').then(jsonOrThrow)
}

export function detectSingle(file, threshold, strict) {
  const form = new FormData()
  form.append('file', file)
  form.append('threshold', threshold)
  form.append('strict', strict)
  return fetch('/api/detect-single', { method: 'POST', body: form }).then(jsonOrThrow)
}

export function startBatch(params) {
  return fetch('/api/batch/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  }).then(jsonOrThrow)
}

export function batchStatus(taskId) {
  return fetch(`/api/batch/status/${taskId}`).then(jsonOrThrow)
}

export function imageUrl(path) {
  return `/api/image?path=${encodeURIComponent(path)}`
}

export function csvUrl(path) {
  return `/api/csv?path=${encodeURIComponent(path)}`
}
