import { useSyncExternalStore } from "react";

export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
export const NO_ANSWER = "The server did not answer.";

// A sleeping server can take minutes to answer (ADR-13).
let status = "checking";
let pending = null;
const listeners = new Set();

function setStatus(next) {
  status = next;
  listeners.forEach((notify) => notify());
}

function subscribe(notify) {
  listeners.add(notify);
  return () => listeners.delete(notify);
}

export function useServerStatus() {
  return useSyncExternalStore(subscribe, () => status);
}

// fetch, not axios: the check must not send the user's token.
async function answers() {
  try {
    const res = await fetch(`${API_BASE}/`, { signal: AbortSignal.timeout(10_000) });
    return (await res.json()).status === "ok";
  } catch {
    return false;
  }
}

async function check() {
  setStatus("checking");
  const slow = setTimeout(() => setStatus("waking"), 3_000);
  const deadline = Date.now() + 5 * 60_000;
  try {
    while (Date.now() < deadline) {
      if (await answers()) return setStatus("ready");
      await new Promise((resolve) => setTimeout(resolve, 3_000));
    }
    setStatus("failed");
    throw new Error(NO_ANSWER);
  } finally {
    clearTimeout(slow);
  }
}

// Callers that arrive during a check share it.
export function waitForServer() {
  pending ??= check().finally(() => {
    pending = null;
  });
  return pending;
}
