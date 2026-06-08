import { QueryClient, QueryFunction } from "@tanstack/react-query";

const API_BASE = "__PORT_5000__".startsWith("__") ? "" : "__PORT_5000__";

// ── API key management ────────────────────────────────────────────────────────
// Fetched once from /api/app-key (public endpoint) and cached for the session.
// Automatically attached to all mutating requests (POST/PUT/DELETE).

let _apiKey: string | null = null;

async function getApiKey(): Promise<string> {
  if (_apiKey) return _apiKey;
  try {
    const res = await fetch(`${API_BASE}/api/app-key`);
    if (res.ok) {
      const data = await res.json();
      _apiKey = data.key as string;
      return _apiKey;
    }
  } catch {}
  return "";
}

async function throwIfResNotOk(res: Response) {
  if (!res.ok) {
    const text = (await res.text()) || res.statusText;
    throw new Error(`${res.status}: ${text}`);
  }
}

export async function apiRequest(
  method: string,
  url: string,
  data?: unknown | undefined,
): Promise<Response> {
  const isMutation = method !== "GET" && method !== "HEAD";
  const headers: Record<string, string> = {};

  if (data) headers["Content-Type"] = "application/json";

  if (isMutation) {
    const key = await getApiKey();
    if (key) headers["X-Api-Key"] = key;
  }

  const res = await fetch(`${API_BASE}${url}`, {
    method,
    headers,
    body: data ? JSON.stringify(data) : undefined,
  });

  await throwIfResNotOk(res);
  return res;
}

// For multipart/form-data uploads (audio files) — attach API key header manually
export async function apiKeyHeader(): Promise<Record<string, string>> {
  const key = await getApiKey();
  return key ? { "X-Api-Key": key } : {};
}

type UnauthorizedBehavior = "returnNull" | "throw";
export const getQueryFn: <T>(options: {
  on401: UnauthorizedBehavior;
}) => QueryFunction<T> =
  ({ on401: unauthorizedBehavior }) =>
  async ({ queryKey }) => {
    const res = await fetch(`${API_BASE}${queryKey.join("/")}`);

    if (unauthorizedBehavior === "returnNull" && res.status === 401) {
      return null;
    }

    await throwIfResNotOk(res);
    return await res.json();
  };

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      queryFn: getQueryFn({ on401: "throw" }),
      refetchInterval: false,
      refetchOnWindowFocus: false,
      staleTime: Infinity,
      retry: false,
    },
    mutations: {
      retry: false,
    },
  },
});
