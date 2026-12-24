import axios from "axios";
import { createClient } from "@supabase/supabase-js";

const url = import.meta.env.VITE_SUPABASE_URL;
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY;

// null until both values are set: the app then runs without sign-in (AUTH_MODE=off).
export const supabase =
  url && key ? createClient(url, key, { auth: { flowType: "pkce" } }) : null;

if (supabase) {
  // axios is only used for our own API, so every call gets the token.
  axios.interceptors.request.use(async (config) => {
    const { data } = await supabase.auth.getSession();
    if (data.session) {
      config.headers.Authorization = `Bearer ${data.session.access_token}`;
    }
    return config;
  });
}
