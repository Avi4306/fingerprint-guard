// Thin fetch wrapper. The bearer token lives in sessionStorage: it clears when the tab closes,
// and it is never written to localStorage or a cookie.

const TOKEN_KEY = "fg_token";
const BASE = "/api";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Storage unavailable (private mode, blocked): the session simply will not persist.
  }
}

// Set by AuthContext so that a 401 anywhere signs the user out.
let onUnauthorized: (() => void) | null = null;
export function setUnauthorizedHandler(handler: (() => void) | null): void {
  onUnauthorized = handler;
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    // Non-JSON error body.
  }
  return res.statusText || `Request failed (${res.status})`;
}

async function handle<T>(res: Response, requireAuth: boolean): Promise<T> {
  if (!res.ok) {
    if (res.status === 401 && requireAuth && onUnauthorized) onUnauthorized();
    throw new ApiError(res.status, await errorMessage(res));
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { headers: { ...authHeaders() } });
  return handle<T>(res, true);
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return handle<T>(res, path !== "/auth/login");
}

export async function apiPostBlob(path: string, body: unknown): Promise<Blob> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    if (res.status === 401 && onUnauthorized) onUnauthorized();
    throw new ApiError(res.status, await errorMessage(res));
  }
  return res.blob();
}

export async function apiUpload<T>(path: string, form: FormData): Promise<T> {
  // No Content-Type header: the browser sets the multipart boundary itself.
  const res = await fetch(`${BASE}${path}`, { method: "POST", headers: authHeaders(), body: form });
  return handle<T>(res, true);
}

// Authenticated images cannot be loaded through <img src>, because that request carries no
// bearer token. Fetch them as blobs and expose an object URL instead.
export async function fetchBlobUrl(path: string): Promise<string> {
  const res = await fetch(`${BASE}${path}`, { headers: authHeaders() });
  if (!res.ok) {
    if (res.status === 401 && onUnauthorized) onUnauthorized();
    throw new ApiError(res.status, await errorMessage(res));
  }
  return URL.createObjectURL(await res.blob());
}

export async function downloadBlob(path: string, filename: string): Promise<void> {
  const url = await fetchBlobUrl(path);
  try {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
