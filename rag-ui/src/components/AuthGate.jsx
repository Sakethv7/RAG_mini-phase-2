import { useEffect, useState } from "react";
import { supabase } from "../supabase";

export default function AuthGate({ children }) {
  const [session, setSession] = useState(null);
  const [ready, setReady] = useState(!supabase);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!supabase) return;
    // Fires once with the stored session, then on every sign-in and sign-out.
    const { data } = supabase.auth.onAuthStateChange((_event, next) => {
      setSession(next);
      setReady(true);
    });
    return () => data.subscription.unsubscribe();
  }, []);

  async function signIn() {
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo: window.location.origin },
    });
    if (error) setError(error.message);
  }

  if (!supabase) return children;
  if (!ready) return null;

  if (!session) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5 space-y-3">
        <button
          onClick={signIn}
          className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium hover:bg-blue-500"
        >
          Sign in with Google
        </button>
        <p className="text-xs text-slate-400">
          Your questions and the matching parts of your documents are sent to
          Google Gemini and TypeSafe Jev.
        </p>
        {error && <p className="text-sm text-slate-300">{error}</p>}
      </div>
    );
  }

  return (
    <>
      <div className="flex justify-end gap-3 text-sm text-slate-400">
        <span>{session.user.email}</span>
        <button onClick={() => supabase.auth.signOut()} className="underline">
          Sign out
        </button>
      </div>
      {children}
    </>
  );
}
