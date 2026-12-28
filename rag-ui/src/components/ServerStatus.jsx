import { useEffect } from "react";
import { NO_ANSWER, useServerStatus, waitForServer } from "../server";

export default function ServerStatus() {
  const status = useServerStatus();

  // Checking on page load also starts a sleeping server before the user signs in.
  useEffect(() => {
    waitForServer().catch(() => {});
  }, []);

  if (status !== "waking" && status !== "failed") return null;

  return (
    <div
      role="status"
      className="rounded-xl border border-amber-700 bg-amber-950 px-5 py-3 text-sm text-amber-100"
    >
      {status === "waking" ? (
        "The server is waking up. This can take 3 minutes."
      ) : (
        <>
          {NO_ANSWER}{" "}
          <button onClick={() => waitForServer().catch(() => {})} className="underline">
            Try again
          </button>
        </>
      )}
    </div>
  );
}
