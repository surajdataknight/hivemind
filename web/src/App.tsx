import "@fontsource-variable/mona-sans/standard.css";
import "./styles.css";
import "./hive.css";
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import type { Session } from "./api";
import { Chat } from "./Chat";
import { Console } from "./Console";
import { Hallway } from "./Door";
import { Panel } from "./Panel";
import { SignIn } from "./SignIn";
import { CONVERSATION_KEY } from "./useChat";

const SESSION_KEY = "hivemind.session";
const WIDE = "(min-width: 1000px)"; // the live map needs a computer's screen; a narrower one gets the plain chat

// three.js is only fetched by a screen that shows the map
const Hive = lazy(() => import("./Hive").then((m) => ({ default: m.Hive })));

function useWide(): boolean {
  const [wide, setWide] = useState(() => matchMedia(WIDE).matches);
  useEffect(() => {
    const query = matchMedia(WIDE), look = () => setWide(query.matches);
    query.addEventListener("change", look);
    return () => query.removeEventListener("change", look);
  }, []);
  return wide;
}

// the session lives in this browser tab only, so a reload keeps the chat and closing the tab signs out
function savedSession(): Session | null {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    const session = raw ? (JSON.parse(raw) as Session) : null;
    return session && new Date(session.expires_at) > new Date() ? session : null;
  } catch {
    return null;
  }
}

export function App() {
  // /panel is the scenario panel, /console the executive's console; every other path is the customer chat, beside
  // the live map on a wide screen
  const path = window.location.pathname;
  if (path.startsWith("/panel")) return <Panel />;
  if (path.startsWith("/console")) return <Console />;
  return <CustomerChat />;
}

function CustomerChat() {
  const [session, setSession] = useState<Session | null>(savedSession);
  const [noMap, setNoMap] = useState(false); // this browser cannot draw it (no webgl)
  const wide = useWide();
  const mapFailed = useCallback(() => setNoMap(true), []);

  const signedIn = (next: Session) => {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(next));
    setSession(next);
  };
  // the customer's sign-in and chat go; the panel key is the presenter's and stays until the tab closes
  const signOut = () => {
    sessionStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(CONVERSATION_KEY);
    setSession(null);
  };

  if (!session) return <SignIn onSignedIn={signedIn} />;
  if (!wide || noMap) return <Chat session={session} onSignOut={signOut} />;
  return (
    <Suspense fallback={<Hallway />}>
      <Hive session={session} onSignOut={signOut} onNoMap={mapFailed} />
    </Suspense>
  );
}
