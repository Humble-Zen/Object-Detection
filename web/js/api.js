const BASE = (window.ODT_API_BASE || "").replace(/\/$/, "");

export const apiUrl = (path) => BASE + path;

export function wsUrl(path) {
  const u = new URL(apiUrl(path), location.href);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  return u.toString();
}

async function errorMessage(res) {
  try {
    const j = await res.json();
    if (typeof j.detail === "string") return j.detail;
    if (Array.isArray(j.detail)) return j.detail.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("; ");
    return JSON.stringify(j);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function api(path, opts = {}) {
  const res = await fetch(apiUrl(path), opts);
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}

/** Upload with progress (fetch has no upload progress events). */
export function uploadVideo(file, config, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl("/api/sessions/video"));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* not json */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body && typeof body.detail === "string" ? body.detail
        : body ? JSON.stringify(body.detail || body) : `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Network error during upload"));
    const fd = new FormData();
    fd.append("file", file);
    fd.append("config", JSON.stringify(config));
    xhr.send(fd);
  });
}
