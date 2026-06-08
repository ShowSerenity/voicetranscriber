// Pipeline URL management
// The Python pipeline runs locally and is exposed via ngrok (or similar tunnel).
// Stored in localStorage when available (published site), falls back to in-memory.

const LS_KEY = "vt_pipeline_url";

// In-memory fallback for iframe previews where localStorage is unavailable
let _memoryUrl = "";

function isStorageAvailable(): boolean {
  try {
    const k = "__vt_test__";
    localStorage.setItem(k, k);
    localStorage.removeItem(k);
    return true;
  } catch {
    return false;
  }
}

export function getPipelineUrl(): string {
  try {
    if (isStorageAvailable()) {
      return localStorage.getItem(LS_KEY) || _memoryUrl;
    }
  } catch {}
  return _memoryUrl;
}

export function setPipelineUrl(url: string) {
  const trimmed = url.trim().replace(/\/$/, ""); // remove trailing slash
  _memoryUrl = trimmed;
  try {
    if (isStorageAvailable()) {
      if (trimmed) {
        localStorage.setItem(LS_KEY, trimmed);
      } else {
        localStorage.removeItem(LS_KEY);
      }
    }
  } catch {}
}

export function clearPipelineUrl() {
  _memoryUrl = "";
  try {
    if (isStorageAvailable()) localStorage.removeItem(LS_KEY);
  } catch {}
}

// Check if the pipeline is reachable at the given URL
export async function checkPipelineHealth(url: string): Promise<boolean> {
  if (!url) return false;
  try {
    const res = await fetch(`${url}/health`, {
      method: "GET",
      // ngrok-free requires this header to skip the warning page
      headers: { "ngrok-skip-browser-warning": "1" },
      signal: AbortSignal.timeout(5000),
    });
    return res.ok;
  } catch {
    return false;
  }
}
